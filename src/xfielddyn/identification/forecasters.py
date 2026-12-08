# xFieldDyn
# Author: Jivesh Dixit
"""
Forecasters built from generic regressors, and reference baselines.

Any object with scikit-learn's ``fit(X, y)`` / ``predict(X)`` -- random
forests, gradient boosting, XGBoost, LightGBM, CatBoost, ridge, k-NN, SVR -- or
an ``xfielddyn.NeuralRegressor`` can be turned into a forecaster:

``RecursiveForecaster``  one-step model applied repeatedly (feedback)
``DirectForecaster``     a separate model for every lead, no feedback

For tree ensembles the direct strategy is usually the better choice: trees
cannot predict outside the range of their training targets, and repeated
feedback tends to collapse the forecast onto that range. Both strategies plug
into ``LIMPipeline`` (e.g. PCA -> DirectForecaster(XGBRegressor)) and into
``experiment.cross_validate``.

Baselines (``PersistenceForecaster``, ``ClimatologyForecaster``,
``DampedPersistenceForecaster``) share the interface, so every skill estimate
can be reported against them on exactly the same folds.

Lead times are in samples of the time axis.
"""

import copy

import jax.numpy as jnp
import numpy as np

from ..base import BaseIdentification


def _clone(estimator):
    """Fresh, unfitted copy: sklearn.clone when available, else a deep copy."""
    try:
        from sklearn.base import clone
        return clone(estimator)
    except Exception:
        return copy.deepcopy(estimator)


def _fresh(spec):
    """A new model from an estimator (cloned) or a zero-argument factory (called)."""
    if hasattr(spec, 'fit') and hasattr(spec, 'predict'):
        return _clone(spec)
    if callable(spec):
        return spec()
    raise TypeError("Expected an estimator with fit/predict or a factory returning one.")


class RegressorAdapter:
    """
    Make any scikit-learn-style regressor accept N-dimensional X and Y.

    Inputs are flattened to (samples, features) and predictions restored to
    the shape of the training targets. Multi-output targets are handled
    natively when the estimator supports them (random forests, extra trees,
    k-NN, linear models, XGBoost >= 1.6); otherwise one clone is fitted per
    output column (LightGBM, sklearn gradient boosting, SVR).

    Parameters
    ----------
    estimator : regressor with fit / predict
    multioutput : {'auto', 'native', 'per_output'}
        'auto' tries a native multi-output fit and falls back to per-output
        clones if the estimator refuses 2-D targets or returns the wrong shape.
    """

    _handles_nd = True

    def __init__(self, estimator, multioutput='auto'):
        if multioutput not in ('auto', 'native', 'per_output'):
            raise ValueError("multioutput must be 'auto', 'native' or 'per_output'")
        self.estimator = estimator
        self.multioutput = multioutput

    def fit(self, X, Y):
        X2 = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1)
        Yn = np.asarray(Y, dtype=float)
        self.out_shape_ = Yn.shape[1:]
        Y2 = Yn.reshape(Yn.shape[0], -1)
        k = Y2.shape[1]

        if k == 1:
            self.mode_ = 'single'
            self.models_ = [_clone(self.estimator).fit(X2, Y2[:, 0])]
            return self

        if self.multioutput in ('auto', 'native'):
            try:
                est = _clone(self.estimator).fit(X2, Y2)
                p = np.asarray(est.predict(X2[:2]))
                if p.ndim != 2 or p.shape[1] != k:
                    raise ValueError("native multi-output prediction has the wrong shape")
                self.mode_ = 'native'
                self.models_ = [est]
                return self
            except Exception:
                if self.multioutput == 'native':
                    raise
        self.mode_ = 'per_output'
        self.models_ = [_clone(self.estimator).fit(X2, Y2[:, j]) for j in range(k)]
        return self

    def predict(self, X):
        X2 = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1)
        if self.mode_ == 'per_output':
            P = np.column_stack([np.asarray(m.predict(X2)).ravel() for m in self.models_])
        else:
            P = np.asarray(self.models_[0].predict(X2))
        return P.reshape((X2.shape[0],) + tuple(self.out_shape_))


def as_regressor(model, multioutput='auto'):
    """Wrap ``model`` in a ``RegressorAdapter`` unless it already handles N-D arrays."""
    if getattr(model, '_handles_nd', False):
        return model
    return RegressorAdapter(model, multioutput)


class _SeriesMixin:
    """``fit_series`` for models that only need lag-``step`` pairs."""

    def fit_series(self, X, lag=None, segment_ids=None, time_steps=None):
        from ..pipeline import make_lagged_pairs
        lag = getattr(self, 'step', 1) if lag is None else lag
        X0, X1, _, _ = make_lagged_pairs(X, lag, segment_ids, time_steps)
        return self.fit(np.asarray(X0), np.asarray(X1))


class RecursiveForecaster(_SeriesMixin, BaseIdentification):
    """
    One-step regressor applied repeatedly: x(t + n*step) by n feedback steps.

    Parameters
    ----------
    regressor : estimator or zero-argument factory
        Cloned at fit time, so the object you pass is never modified.
    step : int
        Samples between the two members of each training pair; lead times must
        be multiples of it.
    multioutput : passed to ``RegressorAdapter``.
    """

    def __init__(self, regressor, step=1, multioutput='auto'):
        self.regressor = regressor
        self.step = int(step)
        self.multioutput = multioutput

    def fit(self, X_t0, X_t1):
        self.model_ = as_regressor(_fresh(self.regressor), self.multioutput)
        self.model_.fit(np.asarray(X_t0), np.asarray(X_t1))
        return self

    def predict(self, X_init, lead_time):
        n = float(lead_time) / self.step
        if abs(n - round(n)) > 1e-9 or n < 0:
            raise ValueError("lead_time must be a non-negative multiple of step.")
        x = np.asarray(X_init, dtype=float)
        for _ in range(int(round(n))):
            x = np.asarray(self.model_.predict(x))
        return jnp.asarray(x)


class DirectForecaster(BaseIdentification):
    """
    A separate model for every lead time, each trained on (x(t), x(t + lead)).

    No feedback, so errors do not compound and a model that cannot
    extrapolate (trees) is not pushed outside its training range. The price is
    one model per lead, and forecasts at different leads are not dynamically
    consistent with each other.

    Parameters
    ----------
    regressor : estimator or zero-argument factory (cloned / called per lead)
    leads : sequence of int
        Lead times in samples.

    Notes
    -----
    Fit with ``fit_series`` (pairs at every lead are built from the record,
    inside segments only). ``fit(X_t0, X_t1)`` is accepted when there is a
    single lead. ``requires_series = True`` tells ``LIMPipeline.fit_series``
    and ``experiment`` to pass the record rather than one set of pairs.
    """

    requires_series = True

    def __init__(self, regressor, leads, multioutput='auto'):
        self.regressor = regressor
        self.leads = [int(l) for l in np.atleast_1d(leads)]
        self.multioutput = multioutput

    def fit_series(self, X, lag=None, segment_ids=None, time_steps=None):
        from ..pipeline import make_lagged_pairs
        self.models_ = {}
        for lead in self.leads:
            X0, X1, _, _ = make_lagged_pairs(X, lead, segment_ids, time_steps)
            m = as_regressor(_fresh(self.regressor), self.multioutput)
            self.models_[lead] = m.fit(np.asarray(X0), np.asarray(X1))
        return self

    def fit(self, X_t0, X_t1):
        if len(self.leads) != 1:
            raise ValueError("DirectForecaster with several leads needs fit_series(X).")
        m = as_regressor(_fresh(self.regressor), self.multioutput)
        self.models_ = {self.leads[0]: m.fit(np.asarray(X_t0), np.asarray(X_t1))}
        return self

    def predict(self, X_init, lead_time):
        lead = int(round(float(lead_time)))
        if lead not in self.models_:
            raise ValueError(f"No model was trained for lead {lead_time}; leads: {self.leads}.")
        return jnp.asarray(self.models_[lead].predict(np.asarray(X_init, dtype=float)))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class PersistenceForecaster(_SeriesMixin, BaseIdentification):
    """x(t + lead) = x(t). The minimum any forecast should beat at short leads."""

    def fit(self, X_t0=None, X_t1=None):
        return self

    def predict(self, X_init, lead_time):
        return jnp.asarray(X_init)


class ClimatologyForecaster(_SeriesMixin, BaseIdentification):
    """x(t + lead) = training mean. The reference for MSSS-type skill."""

    def fit(self, X_t0, X_t1=None):
        X = np.asarray(X_t0, dtype=float) if X_t1 is None else \
            np.concatenate([np.asarray(X_t0, dtype=float), np.asarray(X_t1, dtype=float)])
        self.mean_ = np.nanmean(X, axis=0)
        return self

    def predict(self, X_init, lead_time):
        X = np.asarray(X_init, dtype=float)
        return jnp.asarray(np.broadcast_to(self.mean_, X.shape).copy())


class DampedPersistenceForecaster(_SeriesMixin, BaseIdentification):
    """
    Per-feature AR(1) forecast: mean + a^(lead/step) (x - mean), with a the
    lag-``step`` regression coefficient of each feature on itself. The
    standard "red-noise" benchmark; a dynamical or statistical model that does
    not beat it has learnt nothing beyond each variable's own memory.
    """

    def __init__(self, step=1):
        self.step = int(step)

    def fit(self, X_t0, X_t1):
        X0 = np.asarray(X_t0, dtype=float)
        X1 = np.asarray(X_t1, dtype=float)
        self.mean_ = np.nanmean(np.concatenate([X0, X1]), axis=0)
        a0, a1 = X0 - self.mean_, X1 - self.mean_
        with np.errstate(invalid='ignore', divide='ignore'):
            self.coef_ = np.nansum(a0 * a1, axis=0) / np.nansum(a0 * a0, axis=0)
        self.coef_ = np.where(np.isfinite(self.coef_), self.coef_, 0.0)
        return self

    def predict(self, X_init, lead_time):
        X = np.asarray(X_init, dtype=float)
        return jnp.asarray(self.mean_ + np.sign(self.coef_) ** int(round(lead_time / self.step))
                           * np.abs(self.coef_) ** (lead_time / self.step) * (X - self.mean_))


__all__ = ["RegressorAdapter", "as_regressor", "RecursiveForecaster", "DirectForecaster",
           "PersistenceForecaster", "ClimatologyForecaster", "DampedPersistenceForecaster"]
