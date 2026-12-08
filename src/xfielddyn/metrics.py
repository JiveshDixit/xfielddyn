# xFieldDyn
# Author: Jivesh Dixit
"""
Verification metrics.

All functions accept plain arrays or anything ``np.asarray`` can handle,
including ``xarray.DataArray``, and ignore NaN. Where a metric can be
area-weighted, pass ``weights`` broadcastable against the field; use cos(phi)
(``nn.losses.latitude_weights``), not sqrt(cos(phi)).
"""

import numpy as np


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _prep(a):
    return np.asarray(a, dtype=float)


def _weighted_sum(x, weights, valid):
    if weights is None:
        return np.sum(x[valid])
    w = np.broadcast_to(_prep(weights), x.shape)
    return np.sum((x * w)[valid])


# ---------------------------------------------------------------------------
# Deterministic
# ---------------------------------------------------------------------------

def anomaly_correlation_coefficient(forecast, observation, climatology=None,
                                    weights=None, axis=None):
    """
    Anomaly correlation between a forecast and an observation.

    Both fields are expressed as departures from `climatology` before
    correlating, which is what makes this an *anomaly* correlation: it measures
    skill against a long-term mean state, so a model that only reproduces the
    climatological pattern scores zero rather than nearly one. If the inputs are
    already anomalies (LIM output, for instance), pass ``climatology=0``.

    If `climatology` is omitted the mean of each field is removed instead. That
    is a centred pattern correlation, not an ACC, and it will flatter the
    forecast whenever the climatological pattern is strong -- so pass a
    climatology whenever you have one.

    Parameters
    ----------
    axis : int or tuple of int, optional
        Axes to correlate over. None (default) pools every point into a single
        number. For (time, lat, lon) data, ``axis=(1, 2)`` gives the spatial ACC
        of each map (one value per time, the usual medium-range score) and
        ``axis=0`` the temporal ACC at each grid point (a skill map).
    weights : array, optional
        Broadcastable to the fields; use cos(latitude) for spatial ACC.
    """
    f, o = _prep(forecast), _prep(observation)
    if f.shape != o.shape:
        raise ValueError(f"Shape mismatch: {f.shape} vs {o.shape}.")

    valid = ~(np.isnan(f) | np.isnan(o))
    if climatology is not None:
        c = np.broadcast_to(_prep(climatology), f.shape)
        valid &= ~np.isnan(c)

    if axis is None:
        if not valid.any():
            return np.nan
        if climatology is None:
            # Both means must come from the *same* set of points. Taking each
            # field's own nanmean over its own valid points would leave a
            # residual offset between them whenever the NaN patterns differ, and
            # because the sums below are uncentred that offset does not cancel.
            f_anom = f - np.mean(f[valid])
            o_anom = o - np.mean(o[valid])
        else:
            f_anom, o_anom = f - c, o - c
        num = _weighted_sum(f_anom * o_anom, weights, valid)
        den = np.sqrt(_weighted_sum(f_anom ** 2, weights, valid) *
                      _weighted_sum(o_anom ** 2, weights, valid))
        return float(num / den) if den > 0 else np.nan

    w = np.ones_like(f) if weights is None else np.broadcast_to(_prep(weights), f.shape)
    vm = valid.astype(float)
    if climatology is None:
        cnt = vm.sum(axis=axis, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            f_anom = f - np.where(valid, f, 0).sum(axis=axis, keepdims=True) / cnt
            o_anom = o - np.where(valid, o, 0).sum(axis=axis, keepdims=True) / cnt
    else:
        f_anom, o_anom = f - c, o - c
    fa = np.where(valid, f_anom, 0.0)
    oa = np.where(valid, o_anom, 0.0)
    num = np.sum(w * fa * oa, axis=axis)
    den = np.sqrt(np.sum(w * fa ** 2, axis=axis) * np.sum(w * oa ** 2, axis=axis))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def root_mean_square_error(forecast, observation, weights=None):
    """Area-weighted RMSE, NaN-aware."""
    f, o = _prep(forecast), _prep(observation)
    err = (f - o) ** 2
    valid = ~np.isnan(err)
    if not valid.any():
        return np.nan
    if weights is None:
        return float(np.sqrt(np.mean(err[valid])))
    w = np.broadcast_to(_prep(weights), err.shape)
    return float(np.sqrt(np.sum((err * w)[valid]) / np.sum(w[valid])))


def mean_absolute_error(forecast, observation, weights=None):
    f, o = _prep(forecast), _prep(observation)
    err = np.abs(f - o)
    valid = ~np.isnan(err)
    if not valid.any():
        return np.nan
    if weights is None:
        return float(np.mean(err[valid]))
    w = np.broadcast_to(_prep(weights), err.shape)
    return float(np.sum((err * w)[valid]) / np.sum(w[valid]))


def skill_score(forecast_metric, reference_metric, perfect=0.0):
    """
    Generic skill score: 1 - metric / reference, referenced to a baseline.

    A raw RMSE means very little on its own -- it depends entirely on how
    variable the field is. Compare against persistence or climatology
    (``persistence_forecast``, ``climatology_forecast``); positive means the
    model beats the baseline, and a model that cannot beat persistence at short
    lead times is not forecasting anything.
    """
    denom = reference_metric - perfect
    if denom == 0:
        return np.nan
    return float(1.0 - (forecast_metric - perfect) / denom)


def persistence_forecast(X, lead_time):
    """Baseline that holds the initial state fixed: X[t] predicts X[t + lead_time]."""
    X = _prep(X)
    if lead_time >= X.shape[0]:
        raise ValueError("lead_time exceeds the record length.")
    return X[:-lead_time], X[lead_time:]


def climatology_forecast(X, axis=0):
    """Baseline that always predicts the time mean."""
    return np.nanmean(_prep(X), axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# MJO / bivariate indices
# ---------------------------------------------------------------------------

def bivariate_correlation(forecast_rmm, observed_rmm):
    """
    Bivariate anomaly correlation for a two-component index (RMM1, RMM2).

    The standard MJO forecast skill measure. Both components enter a single
    correlation, so the metric rewards getting amplitude *and* phase right
    together -- a forecast with the correct amplitude in the wrong phase scores
    poorly, which is exactly the behaviour you want and which two separate
    univariate correlations would obscure. The conventional threshold for useful
    skill is 0.5.

    Inputs are (time, 2).
    """
    f, o = _prep(forecast_rmm), _prep(observed_rmm)
    if f.shape[-1] != 2 or o.shape[-1] != 2:
        raise ValueError("Expected (time, 2) arrays for a bivariate index.")
    valid = ~(np.isnan(f).any(axis=-1) | np.isnan(o).any(axis=-1))
    f, o = f[valid], o[valid]

    num = np.sum(f[:, 0] * o[:, 0] + f[:, 1] * o[:, 1])
    den = np.sqrt(np.sum(f[:, 0] ** 2 + f[:, 1] ** 2) *
                  np.sum(o[:, 0] ** 2 + o[:, 1] ** 2))
    return float(num / den) if den > 0 else np.nan


def bivariate_rmse(forecast_rmm, observed_rmm):
    """Bivariate RMSE of a two-component index."""
    f, o = _prep(forecast_rmm), _prep(observed_rmm)
    d = f - o
    valid = ~np.isnan(d).any(axis=-1)
    return float(np.sqrt(np.mean(np.sum(d[valid] ** 2, axis=-1))))


def amplitude_phase_error(forecast_rmm, observed_rmm):
    """
    Decompose bivariate error into amplitude and phase components.

    Bivariate correlation tells you *that* a forecast degrades; this tells you
    how. Models typically lose amplitude first (the forecast MJO weakens too
    quickly) while phase stays reasonable for longer, and the two failures call
    for different fixes -- damping in the loss versus propagation errors in the
    dynamics.

    Returns
    -------
    dict with 'amplitude_error' (positive = forecast too strong), 'phase_error'
    (radians, positive = forecast leads observations), and their absolute means.
    """
    f, o = _prep(forecast_rmm), _prep(observed_rmm)
    valid = ~(np.isnan(f).any(axis=-1) | np.isnan(o).any(axis=-1))
    f, o = f[valid], o[valid]

    amp_f = np.hypot(f[:, 0], f[:, 1])
    amp_o = np.hypot(o[:, 0], o[:, 1])
    amp_err = amp_f - amp_o

    phase_f = np.arctan2(f[:, 1], f[:, 0])
    phase_o = np.arctan2(o[:, 1], o[:, 0])
    phase_err = np.angle(np.exp(1j * (phase_f - phase_o)))   # wrapped to (-pi, pi]

    return {
        "amplitude_error": float(np.mean(amp_err)),
        "mean_abs_amplitude_error": float(np.mean(np.abs(amp_err))),
        "phase_error": float(np.angle(np.mean(np.exp(1j * phase_err)))),
        "mean_abs_phase_error": float(np.mean(np.abs(phase_err))),
        "phase_error_days": float(np.mean(np.abs(phase_err)) / (2 * np.pi) * 45.0),
    }


def mjo_phase(rmm):
    """
    Map RMM pairs onto the conventional eight MJO phases (1-8).

    Phase 1 starts in the Western Hemisphere/Africa octant and the sequence runs
    eastward, matching the standard Wheeler-Hendon diagram.
    """
    r = _prep(rmm)
    ang = np.arctan2(r[:, 1], r[:, 0])
    return (np.floor((ang + np.pi) / (np.pi / 4.0)).astype(int) % 8) + 1


def mjo_amplitude(rmm):
    """sqrt(RMM1^2 + RMM2^2). Events are conventionally counted when this exceeds 1."""
    r = _prep(rmm)
    return np.hypot(r[:, 0], r[:, 1])


# ---------------------------------------------------------------------------
# Ensemble / probabilistic
# ---------------------------------------------------------------------------

def crps_ensemble(ensemble, observation, fair=True, member_axis=0):
    """
    Continuous Ranked Probability Score from an ensemble.

    CRPS scores the whole predicted distribution rather than just its mean, so it
    penalises both a wrong central estimate and a wrong spread. It reduces to MAE
    for a single member, which makes deterministic and ensemble forecasts
    directly comparable.

    ``fair=True`` uses the 1/(m(m-1)) normalisation for the spread term, removing
    the bias that otherwise makes small ensembles look artificially skilful --
    without it, comparing a 10-member to a 50-member ensemble is meaningless.

    Lower is better.
    """
    ens = np.moveaxis(_prep(ensemble), member_axis, 0)
    obs = _prep(observation)
    m = ens.shape[0]
    if m < 2 and fair:
        raise ValueError("The fair estimator needs at least 2 members.")

    skill = np.nanmean(np.abs(ens - obs[None, ...]), axis=0)
    diff = np.abs(ens[:, None, ...] - ens[None, :, ...])
    denom = m * (m - 1) if fair else m * m
    spread = np.nansum(diff, axis=(0, 1)) / (2.0 * denom)
    return skill - spread


def rank_histogram(ensemble, observation, member_axis=0, seed=0):
    """
    Rank of each observation within its ensemble (Talagrand diagram).

    A reliable ensemble gives a flat histogram. A U shape means the ensemble is
    under-dispersed -- the truth keeps falling outside it, which is the usual
    disease of small or poorly perturbed ensembles. A dome means over-dispersion,
    and a slope means bias.

    Ties are broken randomly, which is necessary for the flatness test to be
    valid on discrete or bounded fields such as precipitation.
    """
    rng = np.random.default_rng(seed)
    ens = np.moveaxis(_prep(ensemble), member_axis, 0)
    obs = _prep(observation)
    m = ens.shape[0]

    below = np.sum(ens < obs[None, ...], axis=0)
    ties = np.sum(ens == obs[None, ...], axis=0)
    jitter = rng.integers(0, np.maximum(ties, 1) + 1)
    ranks = below + np.where(ties > 0, jitter, 0)

    counts = np.bincount(ranks.ravel(), minlength=m + 1)[:m + 1]
    return counts, ranks


def spread_skill_ratio(ensemble, observation, member_axis=0):
    """
    Ensemble spread divided by the error of the ensemble mean.

    A well-calibrated ensemble sits near 1 (strictly, near sqrt((m+1)/m)). Below 1
    the ensemble is over-confident; above 1 it is too uncertain. This is the
    cheapest calibration check there is, and worth running before any CRPS
    comparison.
    """
    ens = np.moveaxis(_prep(ensemble), member_axis, 0)
    obs = _prep(observation)
    mean = np.nanmean(ens, axis=0)
    spread = np.sqrt(np.nanmean(np.nanvar(ens, axis=0, ddof=1)))
    rmse = np.sqrt(np.nanmean((mean - obs) ** 2))
    return float(spread / rmse) if rmse > 0 else np.nan


# ---------------------------------------------------------------------------
# Skill scores and categorical / probabilistic verification
# ---------------------------------------------------------------------------

def mean_squared_skill_score(forecast, observation, reference=None, axis=None):
    """
    Mean squared skill score, MSSS = 1 - MSE(forecast) / MSE(reference)
    (Murphy 1988; the WMO SVSLRF score for deterministic long-range forecasts).

    reference : array, optional
        Reference forecast. Default: the climatological forecast, i.e. the mean
        of ``observation`` along ``axis`` -- MSE(reference) is then the
        observed variance. For a fair cross-validated score, pass a reference
        climatology computed without the verifying year.
    axis : int or tuple, optional
        Axes over which the MSEs are averaged (typically the time axis, giving
        a skill map). None pools everything.
    """
    f, o = _prep(forecast), _prep(observation)
    if reference is None:
        ref = np.nanmean(o, axis=axis, keepdims=True)
    else:
        ref = np.broadcast_to(_prep(reference), o.shape)
    valid = ~(np.isnan(f) | np.isnan(o) | np.isnan(np.broadcast_to(ref, o.shape)))
    mse_f = np.nanmean(np.where(valid, (f - o) ** 2, np.nan), axis=axis)
    mse_r = np.nanmean(np.where(valid, (np.broadcast_to(ref, o.shape) - o) ** 2, np.nan), axis=axis)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(mse_r > 0, 1.0 - mse_f / mse_r, np.nan)
    return float(out) if np.ndim(out) == 0 else out


def tercile_thresholds(x, axis=0):
    """Lower and upper tercile boundaries (33.3 and 66.7 percentiles) along `axis`, NaN-aware."""
    q = np.nanpercentile(_prep(x), [100.0 / 3.0, 200.0 / 3.0], axis=axis)
    return q[0], q[1]


def category_probabilities(ensemble, edges, member_axis=0):
    """
    Forecast probability of each category from an ensemble.

    edges : sequence of arrays
        Category boundaries in increasing order, each broadcastable against one
        member (e.g. the output of ``tercile_thresholds``). K boundaries give
        K + 1 categories: below the first, between consecutive ones, above the
        last.

    Returns an array with the categories on a new last axis, summing to one
    over the members that are finite.
    """
    ens = np.moveaxis(_prep(ensemble), member_axis, 0)
    finite = np.isfinite(ens)
    m = finite.sum(axis=0)
    cats = []
    lower = None
    for e in list(edges) + [None]:
        if e is None:
            in_cat = ens >= lower
        elif lower is None:
            in_cat = ens < e
        else:
            in_cat = (ens >= lower) & (ens < e)
        cats.append(np.sum(in_cat & finite, axis=0))
        lower = e
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack(cats, axis=-1) / np.where(m > 0, m, np.nan)[..., None]


def observed_category(observation, edges):
    """Index (0..K) of the category each observation falls in; NaN stays NaN (as float)."""
    o = _prep(observation)
    cat = np.zeros(o.shape, dtype=float)
    for e in edges:
        cat += (o >= np.broadcast_to(_prep(e), o.shape))
    return np.where(np.isnan(o), np.nan, cat)


def brier_score(probability, outcome):
    """Brier score, mean of (p - o)^2 for a binary event (o in {0, 1}). Lower is better."""
    p, o = _prep(probability), _prep(outcome)
    v = ~(np.isnan(p) | np.isnan(o))
    return float(np.mean((p[v] - o[v]) ** 2))


def brier_skill_score(probability, outcome, reference_probability=None):
    """
    BSS = 1 - BS / BS_ref. The default reference is the observed base rate
    (sample climatology); pass e.g. 1/3 for the nominal tercile climatology.
    """
    p, o = _prep(probability), _prep(outcome)
    v = ~(np.isnan(p) | np.isnan(o))
    p, o = p[v], o[v]
    ref = np.mean(o) if reference_probability is None else reference_probability
    bs_ref = float(np.mean((np.broadcast_to(ref, o.shape) - o) ** 2))
    return float(1.0 - np.mean((p - o) ** 2) / bs_ref) if bs_ref > 0 else np.nan


def ranked_probability_score(probabilities, observed_cat):
    """
    Ranked probability score for K ordered categories, averaged over samples:

        RPS = sum_{k=1}^{K-1} (F_k - O_k)^2

    with F and O the cumulative forecast and observed distributions. (Some
    authors divide by K - 1; the RPSS is unaffected.) Lower is better.

    probabilities : (..., K);  observed_cat : (...) integer categories 0..K-1.
    """
    P = _prep(probabilities)
    c = _prep(observed_cat)
    K = P.shape[-1]
    v = ~(np.isnan(c) | np.isnan(P).any(axis=-1))
    P, c = P[v], c[v].astype(int)
    O = (np.arange(K)[None, :] >= c[:, None]).astype(float)       # cumulative obs
    F = np.cumsum(P, axis=-1)
    return float(np.mean(np.sum((F[:, :-1] - O[:, :-1]) ** 2, axis=-1)))


def ranked_probability_skill_score(probabilities, observed_cat, reference_probabilities=None):
    """
    RPSS = 1 - RPS / RPS_ref. The default reference is equal odds for every
    category (1/3 each for terciles), the standard climatological reference.
    """
    P = _prep(probabilities)
    K = P.shape[-1]
    ref = (np.full_like(P, 1.0 / K) if reference_probabilities is None
           else np.broadcast_to(_prep(reference_probabilities), P.shape))
    rps_ref = ranked_probability_score(ref, observed_cat)
    return float(1.0 - ranked_probability_score(P, observed_cat) / rps_ref) if rps_ref > 0 else np.nan


def roc_curve(probability, outcome, thresholds=None):
    """
    Relative operating characteristic for a probabilistic binary forecast.

    An event is "forecast" when the probability is at or above a threshold.
    With the default (every distinct forecast probability as a threshold) the
    trapezoidal area equals the Mann-Whitney estimate of
    P(p_event > p_non-event) + 0.5 P(tie) exactly.

    Returns
    -------
    dict with 'thresholds', 'hit_rate', 'false_alarm_rate' (both including the
    end points (0, 0) and (1, 1)) and 'area'. 0.5 is no skill, 1 is perfect.
    """
    p, o = _prep(probability).ravel(), _prep(outcome).ravel()
    v = ~(np.isnan(p) | np.isnan(o))
    p, o = p[v], o[v].astype(bool)
    n_ev, n_ne = o.sum(), (~o).sum()
    if n_ev == 0 or n_ne == 0:
        raise ValueError("ROC needs both events and non-events.")
    thr = np.unique(p)[::-1] if thresholds is None else np.sort(np.asarray(thresholds, float))[::-1]
    hr = np.array([np.sum((p >= t) & o) / n_ev for t in thr])
    far = np.array([np.sum((p >= t) & ~o) / n_ne for t in thr])
    hr = np.concatenate([[0.0], hr, [1.0]])
    far = np.concatenate([[0.0], far, [1.0]])
    area = float(np.sum(np.diff(far) * 0.5 * (hr[1:] + hr[:-1])))
    return {"thresholds": thr, "hit_rate": hr, "false_alarm_rate": far, "area": area}


__all__ = [
    "anomaly_correlation_coefficient", "root_mean_square_error",
    "mean_absolute_error", "skill_score", "persistence_forecast",
    "climatology_forecast", "bivariate_correlation", "bivariate_rmse",
    "amplitude_phase_error", "mjo_phase", "mjo_amplitude",
    "crps_ensemble", "rank_histogram", "spread_skill_ratio",
    "mean_squared_skill_score", "tercile_thresholds", "category_probabilities",
    "observed_category", "brier_score", "brier_skill_score",
    "ranked_probability_score", "ranked_probability_skill_score", "roc_curve",
]
