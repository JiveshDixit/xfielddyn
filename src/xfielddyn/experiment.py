# xFieldDyn
# Author: Jivesh Dixit
"""
Leak-free evaluation, model comparison, ablation and hyper-parameter tuning.

One workflow for every model in the package -- LIM, CS-LIM, pipelines, Flax
networks, scikit-learn / XGBoost / LightGBM regressors -- so that their skill
can be compared on equal terms.

Configurations
--------------
A model is described by a plain dict::

    config = {
        "model": RandomForestRegressor,        # factory: callable(**params) -> model
        "params": {"n_estimators": 300},
        "scaler_x": "standard",                # name, scaler instance, ("standard", {"per": "channel"}) or None
        "scaler_y": "standard",                # regression task only
        "features": None,                      # keep these indices of the last input axis
        "drop_features": None,                 # or drop these (feature-group ablation)
        "seed_param": None,                    # name of the model's seed argument, if the
                                               # factory hides it (e.g. a lambda **p)
    }

Classes are factories (``RandomForestRegressor(**params)``), so are lambdas::

    {"model": lambda **p: xf.DirectForecaster(XGBRegressor(**p), leads=[1, 3, 6])}

Tasks
-----
task='regression'  X (samples, ...) -> Y (samples, ...); rows are cases.
task='forecast'    X is one record (time, ...) and the target is the record
                   itself ``leads`` steps ahead. Training pairs are formed
                   only from training times (``make_lagged_pairs``), test
                   pairs only from test times, so no pair straddles the split.
                   Models are fitted with ``fit(X_t0, X_t1)`` (with time steps
                   when they accept them) or ``fit_series`` when they declare
                   ``requires_series``; forecasts come from
                   ``predict(X, lead)``. Leads are in samples.

Rigour built in
---------------
* Scalers and models are refitted inside every fold, on training data only.
* Identical folds for every model in a comparison or ablation.
* Pooled skill over all out-of-fold predictions with moving-block bootstrap
  confidence intervals (block length from the data's decorrelation time).
* Paired comparisons: bootstrap CI of the metric difference on the same
  resampled times, and a prewhitened Diebold-Mariano test.
* Seed repeats (``n_repeats``) for stochastic learners.
* Nested cross-validation for honest performance of tuned models.
* A warning when a shuffling splitter is used for forecasting.
"""

import copy
import inspect
import itertools
import warnings

import numpy as np

from .pipeline import make_lagged_pairs
from .preprocessing import make_scaler
from .validation import (BlockTimeSeriesSplit, decorrelation_time, diebold_mariano,
                         moving_block_bootstrap)

__all__ = [
    "METRICS", "merge_config", "cross_validate", "compare_models", "ablation_study", "tune",
    "nested_cross_validate", "Uniform", "LogUniform", "IntUniform", "Choice",
    "CVResult", "ComparisonResult", "TuneResult", "NestedCVResult",
]


# ---------------------------------------------------------------------------
# Metrics on (samples, ...) arrays
# ---------------------------------------------------------------------------

def _flat(y):
    y = np.asarray(y, dtype=float)
    return y.reshape(y.shape[0], -1)


def _rmse(y, p):
    return float(np.sqrt(np.nanmean((_flat(p) - _flat(y)) ** 2)))


def _mae(y, p):
    return float(np.nanmean(np.abs(_flat(p) - _flat(y))))


def _corr(y, p):
    """Mean over outputs of the correlation across samples (temporal ACC per point)."""
    Y, P = _flat(y), _flat(p)
    Ya, Pa = Y - np.nanmean(Y, 0), P - np.nanmean(P, 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.nansum(Ya * Pa, 0) / np.sqrt(np.nansum(Ya ** 2, 0) * np.nansum(Pa ** 2, 0))
    r = r[np.isfinite(r)]
    return float(np.mean(r)) if r.size else np.nan


def _msss(y, p):
    """1 - MSE / MSE(climatology of the verifying sample), pooled over outputs."""
    Y, P = _flat(y), _flat(p)
    mse = np.nansum((P - Y) ** 2)
    ref = np.nansum((Y - np.nanmean(Y, 0)) ** 2)
    return float(1.0 - mse / ref) if ref > 0 else np.nan


METRICS = {"rmse": _rmse, "mae": _mae, "corr": _corr, "msss": _msss}
_GREATER_IS_BETTER = {"rmse": False, "mae": False, "corr": True, "msss": True}


def _resolve_metrics(metrics):
    if metrics is None:
        return dict(METRICS)
    out = {}
    for m in (metrics.items() if isinstance(metrics, dict) else metrics):
        if isinstance(m, tuple):
            out[m[0]] = m[1]
        elif m in METRICS:
            out[m] = METRICS[m]
        else:
            raise ValueError(f"Unknown metric {m!r}; pass a dict of name -> callable.")
    return out


def _greater(metric, greater_is_better=None):
    if greater_is_better is not None:
        return bool(greater_is_better)
    if metric not in _GREATER_IS_BETTER:
        raise ValueError(f"Say whether {metric!r} is better high or low (greater_is_better=).")
    return _GREATER_IS_BETTER[metric]


# ---------------------------------------------------------------------------
# Configuration handling
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG = {"model": None, "params": {}, "scaler_x": None, "scaler_y": None,
                   "features": None, "drop_features": None, "seed_param": None}


def _config(cfg):
    if callable(cfg) and not isinstance(cfg, dict):
        cfg = {"model": cfg}
    out = copy.copy(_DEFAULT_CONFIG)
    unknown = set(cfg) - set(out)
    if unknown:
        raise ValueError(f"Unknown config keys {sorted(unknown)}.")
    out.update(cfg)
    out["params"] = dict(out["params"] or {})
    if out["model"] is None:
        raise ValueError("config needs a 'model'.")
    return out


def merge_config(base, overrides):
    """Copy of ``base`` with ``overrides`` applied; 'params' are merged key by key."""
    out = _config(base)
    for k, v in (overrides or {}).items():
        if k == "params":
            out["params"] = {**out["params"], **v}
        else:
            out[k] = v
    return out


def _seed_name(cfg):
    if cfg["seed_param"]:
        return cfg["seed_param"]
    model = cfg["model"]
    try:
        sig = inspect.signature(model)
    except (TypeError, ValueError):
        return None
    for name in ("seed", "random_state"):
        if name in sig.parameters:
            return name
    return None


def _build(cfg, params, seed):
    model = cfg["model"]
    p = {**cfg["params"], **(params or {})}
    sname = _seed_name(cfg)
    if sname and sname not in p:
        p[sname] = seed
    if hasattr(model, "fit") and not isinstance(model, type):
        m = copy.deepcopy(model)
        if p:
            if not hasattr(m, "set_params"):
                raise TypeError("An estimator instance with params needs set_params; "
                                "pass the class or a factory instead.")
            m.set_params(**p)
        return m
    return model(**p)


def _select(X, cfg):
    feats, drop = cfg["features"], cfg["drop_features"]
    if feats is None and drop is None:
        return X
    n = X.shape[-1]
    keep = np.arange(n) if feats is None else np.atleast_1d(np.asarray(feats))
    if drop is not None:
        keep = np.setdiff1d(keep, np.atleast_1d(np.asarray(drop)))
    if keep.size == 0:
        raise ValueError("Feature selection removed every feature.")
    return X[..., keep]


def _accepts(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# One fold
# ---------------------------------------------------------------------------

def _fit_scaler(spec, A):
    s = make_scaler(spec)
    if s is None:
        return None, A
    return s, np.asarray(s.fit_transform(A))


def _apply(s, A):
    return A if s is None else np.asarray(s.transform(A))


def _invert(s, A):
    return A if s is None else np.asarray(s.inverse_transform(A))


def _run_fold(cfg, params, X, Y, tr, te, task, leads, lag, steps, seg, seed):
    """Returns {lead: (truth, pred, order_key)} for the test indices."""
    from .identification.forecasters import as_regressor

    model = _build(cfg, params, seed)
    if task == "regression":
        Xs = _select(X, cfg)
        sx, Xtr = _fit_scaler(cfg["scaler_x"], Xs[tr])
        sy, Ytr = _fit_scaler(cfg["scaler_y"], Y[tr])
        reg = as_regressor(model)
        reg.fit(Xtr, Ytr)
        P = _invert(sy, np.asarray(reg.predict(_apply(sx, Xs[te]))))
        return {None: (Y[te], P, te.astype(float))}

    Xs = _select(X, cfg)
    sx, _ = _fit_scaler(cfg["scaler_x"], Xs[tr])
    Z = _apply(sx, Xs)
    st_tr = steps[tr]
    sg_tr = None if seg is None else seg[tr]

    if getattr(model, "requires_series", False):
        model.fit_series(Z[tr], segment_ids=sg_tr, time_steps=st_tr)
    else:
        Z0, Z1, s0, s1 = make_lagged_pairs(Z[tr], lag, sg_tr, st_tr)
        kw = {"t0_steps": s0, "t1_steps": s1} if _accepts(model.fit, "t0_steps") else {}
        model.fit(np.asarray(Z0), np.asarray(Z1), **kw)

    out = {}
    sg_te = None if seg is None else seg[te]
    for lead in leads:
        try:
            Z0, _, s0, _ = make_lagged_pairs(Z[te], lead, sg_te, steps[te])
            _, Xtrue, _, _ = make_lagged_pairs(Xs[te], lead, sg_te, steps[te])
        except ValueError:
            continue                                   # no test pairs at this lead
        kw = {"time_steps": s0} if _accepts(model.predict, "time_steps") else {}
        P = _invert(sx, np.asarray(model.predict(np.asarray(Z0), lead, **kw)))
        out[lead] = (np.asarray(Xtrue), P, s0)
    return out


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _auto_block_length(truth):
    """About two decorrelation times of the verifying series (median over outputs)."""
    T = _flat(truth)
    cols = T[:, :: max(1, T.shape[1] // 50)]
    t = [decorrelation_time(cols[:, j]) for j in range(cols.shape[1])
         if np.nanstd(cols[:, j]) > 0]
    t = float(np.median(t)) if t else 1.0
    return int(max(1, min(np.ceil(2 * t), T.shape[0] // 4)))


class CVResult:
    """
    Out-of-fold predictions and skill.

    Attributes
    ----------
    fold_scores : pandas.DataFrame
        One row per (repeat, fold, lead, metric).
    pooled : pandas.DataFrame
        One row per (lead, metric): skill of all out-of-fold predictions
        pooled together (``value``, mean over repeats), the spread across
        repeats (``repeat_std``) and a moving-block bootstrap confidence
        interval (``ci_low``, ``ci_high``).
    predictions : dict
        {(repeat, lead): {'truth', 'pred', 'order'}} in time / sample order.
    """

    def __init__(self, predictions, metrics, fold_records, ci, n_boot, block_length, seed):
        import pandas as pd

        self.predictions = predictions
        self.metric_names = list(metrics)
        self.fold_scores = pd.DataFrame(fold_records,
                                        columns=["repeat", "fold", "lead", "metric", "value"])
        leads = sorted({k[1] for k in predictions}, key=lambda v: (v is None, v))
        repeats = sorted({k[0] for k in predictions})
        rows = []
        self.block_length_ = {}
        for lead in leads:
            per_rep = [predictions[(r, lead)] for r in repeats if (r, lead) in predictions]
            n = per_rep[0]["truth"].shape[0]
            bl = block_length or _auto_block_length(per_rep[0]["truth"])
            self.block_length_[lead] = bl
            idx = moving_block_bootstrap(n, bl, n_boot, seed) if n_boot else None
            for name, fn in metrics.items():
                vals = [fn(d["truth"], d["pred"]) for d in per_rep]
                lo = hi = np.nan
                if idx is not None:
                    boot = np.array([np.mean([fn(d["truth"][i], d["pred"][i]) for d in per_rep])
                                     for i in idx])
                    a = (1.0 - ci) / 2.0
                    lo, hi = np.nanpercentile(boot, [100 * a, 100 * (1 - a)])
                rows.append({"lead": lead, "metric": name, "value": float(np.mean(vals)),
                             "repeat_std": float(np.std(vals)) if len(vals) > 1 else 0.0,
                             "ci_low": float(lo), "ci_high": float(hi), "n": n})
        self.pooled = pd.DataFrame(rows)

    def score(self, metric, lead=None):
        """Pooled value of ``metric``; averaged over leads if ``lead`` is None."""
        sel = self.pooled[self.pooled.metric == metric]
        if lead is not None:
            sel = sel[sel.lead == lead]
        return float(sel.value.mean())

    def summary(self):
        """Mean and standard deviation of the per-fold scores."""
        g = self.fold_scores.groupby(["lead", "metric"], dropna=False).value
        return g.agg(["mean", "std", "count"]).reset_index()


def _folds(splitter, X, groups):
    if splitter is None:
        splitter = BlockTimeSeriesSplit(n_splits=5)
    if _accepts(splitter.split, "groups"):
        return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(X, groups=groups)]
    return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(X)]


def _check_task(task, splitter, X, Y):
    if task not in ("regression", "forecast"):
        raise ValueError("task must be 'regression' or 'forecast'")
    if task == "regression" and Y is None:
        raise ValueError("task='regression' needs Y.")
    if task == "forecast" and getattr(splitter, "shuffles", False):
        warnings.warn("A shuffling splitter on a forecasting task puts neighbouring, "
                      "correlated times in training and test: skill will be inflated. "
                      "Use BlockTimeSeriesSplit / ExpandingWindowSplit, or GroupKFoldSplit "
                      "with years as groups.", RuntimeWarning, stacklevel=3)


def cross_validate(config, X, Y=None, task="regression", leads=(1,), splitter=None,
                   groups=None, metrics=None, n_repeats=1, seed=0, lag=1, time_steps=None,
                   segment_ids=None, ci=0.95, n_boot=1000, block_length=None, folds=None,
                   params=None):
    """
    Cross-validated skill of one model configuration.

    Parameters
    ----------
    config : dict (see module docstring) or a factory
    X, Y : arrays. For task='forecast' only X (the record).
    task : {'regression', 'forecast'}
    leads : sequence of int, forecast task only (in samples).
    splitter : object with ``split(X[, groups])``. Default
        ``BlockTimeSeriesSplit(5)``. For forecasting use a blocked or
        forward-chaining splitter with a gap of a few decorrelation times
        (``validation.suggest_gap``); for exchangeable cases ``KFoldSplit``.
    groups : array, passed to group splitters.
    metrics : list of names from ``METRICS`` or dict name -> fn(truth, pred).
    n_repeats : int
        Refit with seeds ``seed, seed+1, ...`` (models whose factory exposes
        ``seed`` / ``random_state``, or ``config['seed_param']``).
    lag : int
        Training lag for one-step models in the forecast task.
    time_steps, segment_ids : arrays (time,), forecast task
        Positions on the time axis and segment labels (members, seasons), so
        that pairs respect gaps and boundaries.
    ci, n_boot, block_length : bootstrap settings for the pooled skill.
    folds : list of (train, test), optional
        Precomputed folds (overrides ``splitter``).
    params : dict, optional
        Extra model parameters (used by the tuners).

    Returns
    -------
    CVResult
    """
    cfg = _config(config)
    _check_task(task, splitter, X, Y)
    X = np.asarray(X)
    Y = None if Y is None else np.asarray(Y)
    n = X.shape[0]
    steps = np.arange(n) if time_steps is None else np.asarray(time_steps)
    seg = None if segment_ids is None else np.asarray(segment_ids)
    folds = folds if folds is not None else _folds(splitter, X, groups)
    leads = [None] if task == "regression" else [int(l) for l in np.atleast_1d(leads)]
    mets = _resolve_metrics(metrics)

    collected, records = {}, []
    for rep in range(int(n_repeats)):
        for k, (tr, te) in enumerate(folds):
            res = _run_fold(cfg, params, X, Y, tr, te, task, leads, lag, steps, seg, seed + rep)
            for lead, (truth, pred, order) in res.items():
                collected.setdefault((rep, lead), []).append((truth, pred, order))
                for name, fn in mets.items():
                    records.append((rep, k, lead, name, fn(truth, pred)))

    predictions = {}
    for key, parts in collected.items():
        truth = np.concatenate([p[0] for p in parts])
        pred = np.concatenate([p[1] for p in parts])
        order = np.concatenate([p[2] for p in parts])
        o = np.argsort(order, kind="stable")
        predictions[key] = {"truth": truth[o], "pred": pred[o], "order": order[o]}
    if not predictions:
        raise ValueError("No out-of-fold predictions were produced (check leads and folds).")
    return CVResult(predictions, mets, records, ci, n_boot, block_length, seed)


# ---------------------------------------------------------------------------
# Comparison and ablation
# ---------------------------------------------------------------------------

class ComparisonResult:
    """
    Attributes
    ----------
    table : pandas.DataFrame
        One row per (model, lead): pooled metric with CI; difference from the
        reference with a paired block-bootstrap CI; skill relative to the
        reference (1 - metric / reference for error metrics); Diebold-Mariano
        statistic and p-value on squared errors.
    results : dict name -> CVResult
    """

    def __init__(self, table, results):
        self.table = table
        self.results = results


def compare_models(configs, X, Y=None, task="regression", leads=(1,), splitter=None,
                   groups=None, metric="rmse", greater_is_better=None, reference=None,
                   metrics=None, n_repeats=1, seed=0, lag=1, time_steps=None,
                   segment_ids=None, ci=0.95, n_boot=1000, block_length=None):
    """
    Cross-validate several configurations on identical folds and compare them.

    ``reference`` names the configuration everything is compared with (e.g. a
    persistence or LIM baseline); default: the first one. The paired tests use
    the same verification times for both models, which is far more powerful
    than comparing two separately estimated confidence intervals.
    """
    import pandas as pd

    names = list(configs)
    reference = names[0] if reference is None else reference
    if reference not in configs:
        raise KeyError(f"reference {reference!r} is not among the configs.")
    _check_task(task, splitter, X, Y)
    X = np.asarray(X)
    folds = _folds(splitter, X, groups)
    mets = _resolve_metrics(metrics)
    if metric not in mets:
        mets[metric] = METRICS[metric]
    fn = mets[metric]
    gib = _greater(metric, greater_is_better)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = {nm: cross_validate(configs[nm], X, Y, task=task, leads=leads, folds=folds,
                                      metrics=mets, n_repeats=n_repeats, seed=seed, lag=lag,
                                      time_steps=time_steps, segment_ids=segment_ids, ci=ci,
                                      n_boot=n_boot, block_length=block_length)
                   for nm in names}

    ref = results[reference]
    rows = []
    for nm in names:
        res = results[nm]
        for lead in sorted({k[1] for k in res.predictions}, key=lambda v: (v is None, v)):
            reps = sorted(r for r, l in res.predictions if l == lead)
            if not all((r, lead) in ref.predictions for r in reps):
                continue
            A = [res.predictions[(r, lead)] for r in reps]
            B = [ref.predictions[(r, lead)] for r in reps]
            if not all(np.array_equal(a["order"], b["order"]) for a, b in zip(A, B)):
                raise RuntimeError("Out-of-fold samples differ between models; cannot pair.")
            val = float(np.mean([fn(a["truth"], a["pred"]) for a in A]))
            rval = float(np.mean([fn(b["truth"], b["pred"]) for b in B]))
            row = res.pooled[(res.pooled.metric == metric) &
                             ((res.pooled.lead == lead) if lead is not None else res.pooled.lead.isna())]
            n = A[0]["truth"].shape[0]
            bl = block_length or res.block_length_[lead]
            d_lo = d_hi = dm_stat = dm_p = np.nan
            if nm != reference:
                if n_boot:
                    idx = moving_block_bootstrap(n, bl, n_boot, seed + 7)
                    diffs = np.array([np.mean([fn(a["truth"][i], a["pred"][i]) -
                                               fn(b["truth"][i], b["pred"][i])
                                               for a, b in zip(A, B)]) for i in idx])
                    a_ = (1.0 - ci) / 2.0
                    d_lo, d_hi = np.nanpercentile(diffs, [100 * a_, 100 * (1 - a_)])
                ea = np.mean([_flat(a["pred"]) - _flat(a["truth"]) for a in A], axis=0)
                eb = np.mean([_flat(b["pred"]) - _flat(b["truth"]) for b in B], axis=0)
                dm = diebold_mariano(ea, eb, horizon=lead or 1)
                dm_stat, dm_p = dm["statistic"], dm["p_value"]
            if gib:
                rel = val - rval
            else:
                rel = 1.0 - val / rval if rval else np.nan
            rows.append({"model": nm, "lead": lead, "metric": metric, "value": val,
                         "ci_low": float(row.ci_low.iloc[0]) if len(row) else np.nan,
                         "ci_high": float(row.ci_high.iloc[0]) if len(row) else np.nan,
                         "diff_vs_ref": val - rval, "diff_ci_low": float(d_lo),
                         "diff_ci_high": float(d_hi),
                         "skill_vs_ref": rel, "dm_stat": dm_stat, "dm_p": dm_p, "n": n})
    return ComparisonResult(pd.DataFrame(rows), results)


def ablation_study(base, variants, X, Y=None, **kwargs):
    """
    Ablation: the full configuration against variants with parts removed or
    replaced, on identical folds, with paired significance.

    Parameters
    ----------
    base : config dict of the full model.
    variants : dict name -> overrides. Each override is merged into ``base``:
        ``{"drop_features": [3, 4]}``           remove an input group
        ``{"scaler_x": None}``                  no standardization
        ``{"params": {"rollout": 1}}``          switch off a model component
        ``{"model": OtherFactory}``             swap the architecture
    **kwargs : passed to ``compare_models`` (task, leads, splitter, metric, ...).

    Returns a ``ComparisonResult`` whose reference is ``'full'``; a positive
    ``diff_vs_ref`` in an error metric means removing that part hurt.
    """
    configs = {"full": _config(base)}
    for name, over in variants.items():
        if name == "full":
            raise ValueError("'full' is reserved for the base configuration.")
        configs[name] = merge_config(base, over)
    return compare_models(configs, X, Y, reference="full", **kwargs)


# ---------------------------------------------------------------------------
# Hyper-parameter search spaces
# ---------------------------------------------------------------------------

class Uniform:
    def __init__(self, low, high):
        self.low, self.high = float(low), float(high)

    def sample(self, rng):
        return float(rng.uniform(self.low, self.high))


class LogUniform:
    def __init__(self, low, high):
        if low <= 0:
            raise ValueError("LogUniform needs low > 0.")
        self.low, self.high = float(low), float(high)

    def sample(self, rng):
        return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))


class IntUniform:
    """Integers from low to high inclusive."""

    def __init__(self, low, high):
        self.low, self.high = int(low), int(high)

    def sample(self, rng):
        return int(rng.integers(self.low, self.high + 1))


class Choice:
    def __init__(self, options):
        self.options = list(options)

    def sample(self, rng):
        return self.options[int(rng.integers(len(self.options)))]


def _as_dist(v):
    return v if hasattr(v, "sample") else Choice(v)


def _candidates(space, method, n_iter, seed):
    if method == "grid":
        bad = [k for k, v in space.items() if hasattr(v, "sample") and not isinstance(v, Choice)]
        if bad:
            raise ValueError(f"Grid search needs lists of values; got distributions for {bad}.")
        keys = list(space)
        vals = [v.options if isinstance(v, Choice) else list(v) for v in space.values()]
        return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]
    if method == "random":
        rng = np.random.default_rng(seed)
        dists = {k: _as_dist(v) for k, v in space.items()}
        return [{k: d.sample(rng) for k, d in dists.items()} for _ in range(int(n_iter))]
    raise ValueError("method must be 'grid', 'random' or 'optuna'")


def _split_space(space):
    """Separate config-level keys (scaler_x, features, ...) from model params."""
    cfg_keys = {"scaler_x", "scaler_y", "features", "drop_features", "model"}
    return ({k: v for k, v in space.items() if k in cfg_keys},
            {k: v for k, v in space.items() if k not in cfg_keys})


class TuneResult:
    """
    Attributes
    ----------
    best_params : dict      (model parameters and any config-level choices)
    best_score : float
    best_config : dict      ``config`` with the best choices merged in
    table : pandas.DataFrame, one row per candidate, best first
    """

    def __init__(self, table, best_params, best_score, best_config):
        self.table = table
        self.best_params = best_params
        self.best_score = best_score
        self.best_config = best_config


def tune(config, space, X, Y=None, method="random", n_iter=20, scoring="rmse",
         greater_is_better=None, lead=None, task="regression", leads=(1,), splitter=None,
         groups=None, n_repeats=1, seed=0, lag=1, time_steps=None, segment_ids=None,
         folds=None, metric_fn=None, verbose=False):
    """
    Hyper-parameter search by cross-validation.

    Parameters
    ----------
    space : dict name -> list (grid / random choice) or ``Uniform``,
        ``LogUniform``, ``IntUniform``, ``Choice``. Names are model parameters,
        or config keys -- ``scaler_x``, ``scaler_y``, ``features``,
        ``drop_features``, ``model`` -- so the standardization or the input
        set can be tuned alongside the model.
    method : {'grid', 'random', 'optuna'}
        'optuna' uses Optuna's TPE sampler (``pip install optuna``) with
        ``n_iter`` trials.
    scoring : str
        A name from ``METRICS``, or any name together with ``metric_fn``
        (callable(truth, pred) -> float) and ``greater_is_better``.
    lead : int, optional
        Forecast task: lead whose skill is optimised; default the mean over
        ``leads``.

    The score is the pooled out-of-fold skill (no bootstrap during the
    search). The best score of a search is optimistically biased -- use
    ``nested_cross_validate`` to report performance.
    """
    import pandas as pd

    base = _config(config)
    gib = _greater(scoring, greater_is_better)
    if metric_fn is not None:
        score_metric = {scoring: metric_fn}
    elif scoring in METRICS:
        score_metric = {scoring: METRICS[scoring]}
    else:
        raise ValueError(f"Unknown scoring {scoring!r}; pass metric_fn=.")
    X = np.asarray(X)
    _check_task(task, splitter, X, Y)
    folds = folds if folds is not None else _folds(splitter, X, groups)

    def evaluate(choice):
        cfg_part, par_part = _split_space(choice)
        cfg = merge_config(base, {**cfg_part, "params": par_part})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = cross_validate(cfg, X, Y, task=task, leads=leads, folds=folds,
                                 metrics=score_metric,
                                 n_repeats=n_repeats, seed=seed, lag=lag,
                                 time_steps=time_steps, segment_ids=segment_ids, n_boot=0)
        return res.score(scoring, lead)

    rows = []
    if method == "optuna":
        try:
            import optuna
        except ImportError as exc:
            raise ImportError("method='optuna' needs Optuna: pip install optuna") from exc

        def suggest(trial, name, d):
            if isinstance(d, LogUniform):
                return trial.suggest_float(name, d.low, d.high, log=True)
            if isinstance(d, Uniform):
                return trial.suggest_float(name, d.low, d.high)
            if isinstance(d, IntUniform):
                return trial.suggest_int(name, d.low, d.high)
            opts = d.options if isinstance(d, Choice) else list(d)
            i = trial.suggest_categorical(name + "__index", list(range(len(opts))))
            return opts[i]

        def objective(trial):
            choice = {k: suggest(trial, k, v) for k, v in space.items()}
            s = evaluate(choice)
            rows.append({**{f"param_{k}": v for k, v in choice.items()}, "score": s,
                         "_choice": choice})
            return s

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize" if gib else "minimize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=int(n_iter))
    else:
        for i, choice in enumerate(_candidates(space, method, n_iter, seed)):
            s = evaluate(choice)
            rows.append({**{f"param_{k}": v for k, v in choice.items()}, "score": s,
                         "_choice": choice})
            if verbose:
                print(f"[{i + 1}] {choice} -> {scoring} = {s:.5g}")

    table = pd.DataFrame(rows)
    valid = table[np.isfinite(table.score.astype(float))]
    if valid.empty:
        raise RuntimeError("Every candidate failed to produce a finite score.")
    best_i = valid.score.idxmax() if gib else valid.score.idxmin()
    best = table.loc[best_i, "_choice"]
    cfg_part, par_part = _split_space(best)
    best_config = merge_config(base, {**cfg_part, "params": par_part})
    table = table.sort_values("score", ascending=not gib).reset_index(drop=True)
    return TuneResult(table.drop(columns="_choice"), best, float(table.score.iloc[0]), best_config)


# ---------------------------------------------------------------------------
# Nested cross-validation
# ---------------------------------------------------------------------------

class NestedCVResult:
    """
    Attributes
    ----------
    outer : CVResult        honest skill of the whole tuning procedure
    best_params : list      chosen parameters in each outer fold
    inner_scores : list     best inner score in each outer fold (optimistic)
    """

    def __init__(self, outer, best_params, inner_scores):
        self.outer = outer
        self.best_params = best_params
        self.inner_scores = inner_scores


def nested_cross_validate(config, space, X, Y=None, outer_splitter=None, inner_splitter=None,
                          groups=None, method="random", n_iter=20, scoring="rmse",
                          greater_is_better=None, lead=None, task="regression", leads=(1,),
                          metrics=None, n_repeats=1, seed=0, lag=1, time_steps=None,
                          segment_ids=None, ci=0.95, n_boot=1000, block_length=None,
                          metric_fn=None):
    """
    Nested cross-validation: tune inside each outer training set, evaluate the
    tuned model on the outer test set it never saw.

    The skill reported by a plain ``tune`` is the maximum over many candidates
    on the same folds and is biased upward; the outer score here is not. The
    spread of ``best_params`` across outer folds shows how stable the choice
    is.
    """
    X = np.asarray(X)
    Y = None if Y is None else np.asarray(Y)
    n = X.shape[0]
    steps = np.arange(n) if time_steps is None else np.asarray(time_steps)
    seg = None if segment_ids is None else np.asarray(segment_ids)
    g = None if groups is None else np.asarray(groups)
    _check_task(task, outer_splitter, X, Y)
    outer = _folds(outer_splitter, X, g)
    leads_l = [None] if task == "regression" else [int(l) for l in np.atleast_1d(leads)]
    mets = _resolve_metrics(metrics)
    base = _config(config)

    chosen, inner_scores, collected, records = [], [], {}, []
    for k, (tr, te) in enumerate(outer):
        tr = np.asarray(tr)
        sub_kw = dict(task=task, leads=leads, splitter=inner_splitter,
                      groups=None if g is None else g[tr], n_repeats=1, seed=seed, lag=lag,
                      time_steps=steps[tr], segment_ids=None if seg is None else seg[tr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tres = tune(base, space, X[tr], None if Y is None else Y[tr], method=method,
                        n_iter=n_iter, scoring=scoring, greater_is_better=greater_is_better,
                        lead=lead, metric_fn=metric_fn, **sub_kw)
        chosen.append(tres.best_params)
        inner_scores.append(tres.best_score)
        for rep in range(int(n_repeats)):
            res = _run_fold(tres.best_config, None, X, Y, tr, np.asarray(te), task, leads_l,
                            lag, steps, seg, seed + rep)
            for ld, (truth, pred, order) in res.items():
                collected.setdefault((rep, ld), []).append((truth, pred, order))
                for name, fn in mets.items():
                    records.append((rep, k, ld, name, fn(truth, pred)))

    predictions = {}
    for key, parts in collected.items():
        truth = np.concatenate([p[0] for p in parts])
        pred = np.concatenate([p[1] for p in parts])
        order = np.concatenate([p[2] for p in parts])
        o = np.argsort(order, kind="stable")
        predictions[key] = {"truth": truth[o], "pred": pred[o], "order": order[o]}
    outer_res = CVResult(predictions, mets, records, ci, n_boot, block_length, seed)
    return NestedCVResult(outer_res, chosen, inner_scores)
