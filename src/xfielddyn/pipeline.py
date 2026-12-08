# xFieldDyn
# Author: Jivesh Dixit
"""
Pipelines: preprocessing -> (decomposition) -> identification -> back again.

Time-dependent preprocessing
----------------------------
A ``Detrender`` in linear or harmonic mode subtracts something that depends on
*when* each sample was taken. The pipelines therefore carry a time stamp (in
samples, on the original time axis) for every row they handle:

* ``fit_series(X, lag)`` takes one continuous record (optionally split into
  segments) and builds the lagged pairs itself. Preprocessors and the
  decomposition are fitted once on the record, never on duplicated rows. This is
  the recommended entry point.
* ``fit(X_t0, X_t1, lag=...)`` or ``fit(X_t0, X_t1, t0_steps=..., t1_steps=...)``
  for pairs you built yourself. If a time-dependent preprocessor is present and
  no time information is given, ``fit`` raises rather than guessing.
* ``predict(X_init, lead_time, time_steps=...)`` transforms the initial state at
  its own time and adds the trend / seasonal cycle back at the *verification*
  time, ``time_steps + lead_time * lead_scale``.
"""

import inspect
import warnings

import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Lagged pairs
# ---------------------------------------------------------------------------

def make_lagged_pairs(X, lag, segment_ids=None, time_steps=None):
    """
    Build (state, state + lag) training pairs that never straddle a gap.

    Parameters
    ----------
    X : array (samples, ...)
    lag : int
        Lag in samples of the time axis.
    segment_ids : array (samples,), optional
        Label of the contiguous segment each sample belongs to: an ensemble
        member, a year when only JJAS is kept, separate cruises, and so on. A
        pair is formed only inside a segment.
    time_steps : array (samples,), optional
        Integer position of each sample on the time axis. With it, a pair is
        formed only when the two samples are exactly ``lag`` steps apart, so a
        record with missing dates or a seasonal subset is handled correctly even
        without segment labels. Without it the rows are taken as contiguous.

    Returns
    -------
    X_t0, X_t1, t0_steps, t1_steps
    """
    X = jnp.asarray(X)
    n = X.shape[0]
    lag = int(lag)
    if lag < 1:
        raise ValueError("lag must be a positive integer.")

    steps = np.arange(n, dtype=np.int64) if time_steps is None else np.asarray(time_steps)
    if steps.shape != (n,):
        raise ValueError(f"time_steps must have shape ({n},).")
    if not np.allclose(steps, np.round(steps)):
        raise ValueError("time_steps must be integer sample positions.")
    steps = np.round(steps).astype(np.int64)

    if segment_ids is None:
        seg = np.zeros(n, dtype=np.int64)
    else:
        seg_raw = np.asarray(segment_ids)
        if seg_raw.shape != (n,):
            raise ValueError(f"segment_ids must have shape ({n},).")
        _, seg = np.unique(seg_raw, return_inverse=True)
        seg = seg.astype(np.int64)

    span = int(steps.max() - steps.min()) + lag + 1
    key = seg * span + (steps - steps.min())
    if np.unique(key).size != n:
        raise ValueError("Duplicate (segment, time step) entries; pass segment_ids "
                         "to separate ensemble members or other repeated dates.")

    order = np.argsort(key)
    sorted_keys = key[order]
    target = key + lag
    pos = np.clip(np.searchsorted(sorted_keys, target), 0, n - 1)
    found = sorted_keys[pos] == target
    i0 = np.where(found)[0]
    i1 = order[pos[found]]
    if i0.size == 0:
        raise ValueError(f"No pairs {lag} steps apart were found.")
    return X[i0], X[i1], steps[i0].astype(float), steps[i1].astype(float)


# ---------------------------------------------------------------------------
# Shared preprocessing chain
# ---------------------------------------------------------------------------

def _accepts(method, name):
    try:
        return name in inspect.signature(method).parameters
    except (TypeError, ValueError):            # pragma: no cover - builtins
        return False


def _call(method, X, time_steps):
    """
    Call one preprocessing method, passing time information when the step uses it.

    Steps that accept ``time_steps`` get the full per-row stamps. Steps that only
    accept the older ``start_time_step`` get the first stamp, provided the rows
    are contiguous; otherwise there is no correct way to call them and an error
    is raised. Steps that take neither are called plainly.
    """
    if _accepts(method, 'time_steps'):
        return method(X, time_steps=time_steps)
    if _accepts(method, 'start_time_step'):
        if time_steps is None:
            return method(X, start_time_step=0)
        ts = np.asarray(time_steps, dtype=float)
        if ts.size > 1 and not np.allclose(np.diff(ts), 1.0):
            raise ValueError(
                f"{type(getattr(method, '__self__', method)).__name__} only accepts "
                "start_time_step, but these rows are not contiguous in time.")
        return method(X, start_time_step=float(ts[0]))
    return method(X)


def _is_time_dependent(step):
    if hasattr(step, 'method') and getattr(step, 'method') == 'mean':
        return False
    return any(_accepts(getattr(step, m, None), name)
               for m in ('fit_transform', 'transform')
               for name in ('time_steps', 'start_time_step')
               if getattr(step, m, None) is not None)


def _decomp_fit(decomp, X, compute_significance, effective_dof):
    """Call ``decomp.fit`` with only the keyword arguments it understands."""
    kwargs = {}
    if _accepts(decomp.fit, 'compute_significance'):
        kwargs['compute_significance'] = compute_significance
    elif compute_significance:
        warnings.warn(f"{type(decomp).__name__} has no significance test; "
                      "compute_significance ignored.", RuntimeWarning, stacklevel=3)
    if _accepts(decomp.fit, 'effective_dof'):
        kwargs['effective_dof'] = effective_dof
    return decomp.fit(X, **kwargs)


class _PreprocessedPipeline:
    """Shared preprocessing chain and time bookkeeping for the pipelines below."""

    def __init__(self, preprocessors=None, lead_scale=1.0):
        self.preprocessors = list(preprocessors or [])
        self.lead_scale = float(lead_scale)

    @property
    def requires_series(self):
        """True when the identification model must see the whole record (e.g.
        ``DirectForecaster``), so callers should use ``fit_series``."""
        return bool(getattr(getattr(self, 'ident', None), 'requires_series', False))

    @property
    def time_dependent_(self):
        return any(_is_time_dependent(s) for s in self.preprocessors)

    def _forward(self, X, fit=False, time_steps=None):
        for step in self.preprocessors:
            method = step.fit_transform if fit else step.transform
            X = _call(method, X, time_steps)
        return X

    def _backward(self, X, time_steps=None):
        for step in reversed(self.preprocessors):
            X = _call(step.inverse_transform, X, time_steps)
        return X

    def _pair_steps(self, X_t0, X_t1, lag, t0_steps, t1_steps):
        n0, n1 = X_t0.shape[0], X_t1.shape[0]
        if t0_steps is None and t1_steps is None and lag is not None:
            t0_steps = np.arange(n0, dtype=float)
            t1_steps = t0_steps + float(lag)
        if (t0_steps is None) != (t1_steps is None):
            raise ValueError("Pass both t0_steps and t1_steps, or neither.")
        if t0_steps is None:
            if self.time_dependent_:
                raise ValueError(
                    "A time-dependent preprocessor (e.g. Detrender in linear or "
                    "harmonic mode) needs to know when each sample was taken. Use "
                    "fit_series(X, lag), or pass lag= (rows of X_t0 contiguous from "
                    "step 0) or t0_steps= and t1_steps=.")
            return None, None
        t0 = np.asarray(t0_steps, dtype=float)
        t1 = np.asarray(t1_steps, dtype=float)
        if t0.shape != (n0,) or t1.shape != (n1,):
            raise ValueError("t0_steps / t1_steps must have one entry per row.")
        return t0, t1

    @staticmethod
    def _init_steps(n, start_time_step, time_steps):
        if time_steps is not None:
            ts = np.asarray(time_steps, dtype=float).ravel()
            if ts.size == 1 and n > 1:
                ts = np.full(n, ts[0])
            if ts.size != n:
                raise ValueError(f"time_steps has {ts.size} entries for {n} initial states.")
            return ts
        return float(start_time_step) + np.arange(n, dtype=float)

    def _preprocess_pairs(self, X_t0, X_t1, t0, t1):
        if not self.preprocessors:
            return X_t0, X_t1
        joint_steps = None if t0 is None else np.concatenate([t0, t1])
        joint = self._forward(jnp.vstack([X_t0, X_t1]), fit=True, time_steps=joint_steps)
        n = X_t0.shape[0]
        return joint[:n], joint[n:]


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

class LIMPipeline(_PreprocessedPipeline):
    """
    Preprocessing -> decomposition -> identification.

    Parameters
    ----------
    decomposition_model : BaseDecomposition
    identification_model : BaseIdentification
    preprocessors : sequence, optional
        Transformers with ``fit_transform`` / ``transform`` / ``inverse_transform``
        applied before decomposition and undone after prediction -- typically
        ``Detrender`` and a scaler.
    lead_scale : float
        Samples per unit of ``lead_time``. With the usual setup (``tau`` and the
        lead times counted in samples) leave it at 1. If you fitted a monthly LIM
        with ``tau`` in years, it is 12.

    Notes
    -----
    With ``fit(X_t0, X_t1)`` the decomposition is fitted on t0 and t1 stacked
    together, so both ends of every pair live in the same reduced basis. Most
    rows then appear twice, which is harmless for the patterns but would double
    the sample count in North's rule; the default ``effective_dof`` is therefore
    the number of pairs, not the number of stacked rows. Pass a proper estimate
    (``validation.effective_dof_field``) for autocorrelated data.
    """

    def __init__(self, decomposition_model, identification_model, preprocessors=None,
                 lead_scale=1.0):
        super().__init__(preprocessors, lead_scale)
        self.decomp = decomposition_model
        self.ident = identification_model

    def fit(self, X_t0, X_t1, compute_significance=False, effective_dof=None,
            lag=None, t0_steps=None, t1_steps=None):
        X_t0, X_t1 = jnp.asarray(X_t0), jnp.asarray(X_t1)
        t0, t1 = self._pair_steps(X_t0, X_t1, lag, t0_steps, t1_steps)
        X_t0, X_t1 = self._preprocess_pairs(X_t0, X_t1, t0, t1)

        dof = effective_dof if effective_dof is not None else float(X_t0.shape[0])
        _decomp_fit(self.decomp, jnp.vstack([X_t0, X_t1]), compute_significance, dof)
        self.ident.fit(self.decomp.transform(X_t0), self.decomp.transform(X_t1))
        return self

    def fit_series(self, X, lag=1, segment_ids=None, time_steps=None,
                   compute_significance=False, effective_dof=None):
        """
        Fit from one continuous record (or a set of segments).

        Preprocessors and the decomposition see every sample exactly once, at
        its true time; the lagged pairs are formed afterwards, inside segments
        only (see ``make_lagged_pairs``).
        """
        X = jnp.asarray(X)
        steps = (np.arange(X.shape[0], dtype=float) if time_steps is None
                 else np.asarray(time_steps, dtype=float))
        if self.preprocessors:
            X = self._forward(X, fit=True, time_steps=steps)
        _decomp_fit(self.decomp, X, compute_significance, effective_dof)
        Z = self.decomp.transform(X)
        if getattr(self.ident, 'requires_series', False):
            self.ident.fit_series(Z, segment_ids=segment_ids,
                                  time_steps=None if time_steps is None else steps)
            return self
        Z0, Z1, _, _ = make_lagged_pairs(Z, lag, segment_ids,
                                         None if time_steps is None else steps)
        self.ident.fit(Z0, Z1)
        return self

    def predict(self, X_init, lead_time, start_time_step=0, time_steps=None):
        """
        Forecast ``lead_time`` ahead from each row of ``X_init``.

        ``time_steps`` gives the time of each initial state (a scalar is
        broadcast, which is what ensemble members sharing a start date need).
        Without it the rows are taken as consecutive from ``start_time_step``.
        """
        X_init = jnp.asarray(X_init)
        ts = self._init_steps(X_init.shape[0], start_time_step, time_steps)
        X = self._forward(X_init, time_steps=ts) if self.preprocessors else X_init
        pred_reduced = self.ident.predict(self.decomp.transform(X), lead_time)
        pred = self.decomp.inverse_transform(pred_reduced)
        if not self.preprocessors:
            return pred
        return self._backward(pred, ts + float(lead_time) * self.lead_scale)


class DirectPipeline(_PreprocessedPipeline):
    """Skips decomposition and feeds the (possibly spatial) state straight to the model."""

    def __init__(self, identification_model, preprocessors=None, lead_scale=1.0):
        super().__init__(preprocessors, lead_scale)
        self.ident = identification_model

    def fit(self, X_t0, X_t1, compute_significance=False, effective_dof=None,
            lag=None, t0_steps=None, t1_steps=None):
        # compute_significance / effective_dof are accepted for interface
        # symmetry and ignored: there is no decomposition to test.
        X_t0, X_t1 = jnp.asarray(X_t0), jnp.asarray(X_t1)
        t0, t1 = self._pair_steps(X_t0, X_t1, lag, t0_steps, t1_steps)
        X_t0, X_t1 = self._preprocess_pairs(X_t0, X_t1, t0, t1)
        self.ident.fit(X_t0, X_t1)
        return self

    def fit_series(self, X, lag=1, segment_ids=None, time_steps=None, **_ignored):
        X = jnp.asarray(X)
        steps = (np.arange(X.shape[0], dtype=float) if time_steps is None
                 else np.asarray(time_steps, dtype=float))
        if self.preprocessors:
            X = self._forward(X, fit=True, time_steps=steps)
        if getattr(self.ident, 'requires_series', False):
            self.ident.fit_series(X, segment_ids=segment_ids,
                                  time_steps=None if time_steps is None else steps)
            return self
        X0, X1, _, _ = make_lagged_pairs(X, lag, segment_ids,
                                         None if time_steps is None else steps)
        self.ident.fit(X0, X1)
        return self

    def predict(self, X_init, lead_time, start_time_step=0, time_steps=None):
        X_init = jnp.asarray(X_init)
        ts = self._init_steps(X_init.shape[0], start_time_step, time_steps)
        X = self._forward(X_init, time_steps=ts) if self.preprocessors else X_init
        pred = self.ident.predict(X, lead_time)
        if not self.preprocessors:
            return pred
        return self._backward(pred, ts + float(lead_time) * self.lead_scale)


__all__ = ["LIMPipeline", "DirectPipeline", "make_lagged_pairs"]
