# xFieldDyn
# Author: Jivesh Dixit
"""
Flax/Optax training engine and the neural models built on it.

``NeuralInverseModel``         state(t) -> state(t + 1), fed back autoregressively
``WindowedNeuralInverseModel`` window of past states -> next state (LSTM, ConvLSTM)
``NeuralRegressor``            predictors -> target, no feedback (downscaling,
                               index prediction, direct multi-lead forecasting)

All three accept any ``flax.linen.Module`` (bring your own architecture) and
share one training loop, which handles:

* Dropout and other stochastic layers: a fresh ``'dropout'`` PRNG key is passed
  at every training step; inference is deterministic.
* BatchNorm: running statistics are kept in the train state and updated during
  training; inference uses the running averages.
* A training / inference switch: if the module's ``__call__`` has a ``train``
  (or ``training``) argument it receives True while training and False
  otherwise; a ``deterministic`` argument receives the opposite.
* Validation and early stopping: a held-out tail (time order, with an optional
  gap) or random subset of the training data, or explicit validation data;
  the best parameters are restored at the end.
* Reproducibility: one ``seed`` controls initialisation, shuffling and dropout;
  ``save`` / ``load`` serialise the trained variables.
"""

import inspect
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state

from ..base import BaseIdentification


def default_loss(pred, target):
    return jnp.mean(optax.l2_loss(pred, target))


class _State(train_state.TrainState):
    batch_stats: Any = None


def _train_flag(module):
    """(argument name, inverted) for the module's train/deterministic switch, or None."""
    try:
        params = inspect.signature(type(module).__call__).parameters
    except (TypeError, ValueError):            # pragma: no cover
        return None
    for name in ('train', 'training'):
        if name in params:
            return (name, False)
    if 'deterministic' in params:
        return ('deterministic', True)
    return None


def _flag_kwargs(flag, train):
    if flag is None:
        return {}
    name, inverted = flag
    return {name: (not train) if inverted else train}


def _forward(apply_fn, params, batch_stats, x, train, rng, flag, has_bn):
    variables = {'params': params}
    if has_bn:
        variables['batch_stats'] = batch_stats
    kw = _flag_kwargs(flag, train)
    rngs = {'dropout': rng} if (train and rng is not None) else None
    if has_bn and train:
        out, upd = apply_fn(variables, x, rngs=rngs, mutable=['batch_stats'], **kw)
        return out, upd['batch_stats']
    return apply_fn(variables, x, rngs=rngs, **kw), batch_stats


def _rollout_loss(params, batch_stats, apply_fn, X0, Y, rng, loss_fn, rollout, mode,
                  flag, has_bn, train):
    """
    Mean loss over an unrolled forecast. `rollout` and `mode` are static, so the
    loop is unrolled at trace time and gradients flow through every step.

    mode='state'   -- output fed back as the next input
    mode='window'  -- output appended to a sliding window
    mode='regress' -- single pass (rollout must be 1)
    """
    x = X0
    total = 0.0
    for k in range(rollout):
        sub = None if rng is None else jax.random.fold_in(rng, k)
        out, batch_stats = _forward(apply_fn, params, batch_stats, x, train, sub, flag, has_bn)
        total = total + loss_fn(out, Y[:, k])
        if mode == 'state':
            x = out
        elif mode == 'window':
            x = jnp.concatenate([x[:, 1:], out[:, None]], axis=1)
    return total / rollout, batch_stats


@partial(jax.jit, static_argnames=['loss_fn', 'rollout', 'mode', 'flag', 'has_bn'])
def _train_step(state, X0, Y, rng, loss_fn, rollout, mode, flag, has_bn):
    def f(params):
        return _rollout_loss(params, state.batch_stats, state.apply_fn, X0, Y, rng,
                             loss_fn, rollout, mode, flag, has_bn, True)

    (loss, new_bs), grads = jax.value_and_grad(f, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    if has_bn:
        state = state.replace(batch_stats=new_bs)
    return state, loss


@partial(jax.jit, static_argnames=['loss_fn', 'rollout', 'mode', 'flag', 'has_bn'])
def _eval_loss(state, X0, Y, loss_fn, rollout, mode, flag, has_bn):
    loss, _ = _rollout_loss(state.params, state.batch_stats, state.apply_fn, X0, Y, None,
                            loss_fn, rollout, mode, flag, has_bn, False)
    return loss


@partial(jax.jit, static_argnames=['apply_fn', 'flag', 'has_bn'])
def _infer(params, batch_stats, apply_fn, x, flag, has_bn):
    out, _ = _forward(apply_fn, params, batch_stats, x, False, None, flag, has_bn)
    return out


class _FlaxTrainer:
    """Shared training loop. Subclasses set ``_mode`` and build (X0, Y) pairs."""

    _mode = 'state'
    _handles_nd = True          # takes N-D arrays directly (no adapter needed)

    def __init__(self, network, optimizer, loss_fn=None, epochs=100, batch_size=32, seed=42,
                 rollout=1, *, validation_fraction=0.0, validation_split='tail',
                 validation_gap=0, patience=None, min_delta=0.0, restore_best=True,
                 verbose=False):
        self.model = network
        self.optimizer = optimizer
        self.loss_fn = loss_fn or default_loss
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rollout = int(rollout)
        self.validation_fraction = float(validation_fraction)
        self.validation_split = validation_split
        self.validation_gap = int(validation_gap)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.restore_best = restore_best
        self.verbose = verbose
        self.key = jax.random.PRNGKey(self.seed)
        self.state_ = None
        self.history_ = []
        self.val_history_ = []
        self.best_epoch_ = None

    # -- state --------------------------------------------------------------

    def _init_state(self, X0):
        self.key, k_init, k_drop = jax.random.split(jax.random.PRNGKey(self.seed), 3)
        self._flag = _train_flag(self.model)
        dummy = jnp.ones((1, *X0.shape[1:]), dtype=X0.dtype)
        variables = self.model.init({'params': k_init, 'dropout': k_drop}, dummy,
                                    **_flag_kwargs(self._flag, False))
        self._has_bn = 'batch_stats' in variables
        self.state_ = _State.create(apply_fn=self.model.apply, params=variables['params'],
                                    tx=self.optimizer,
                                    batch_stats=variables.get('batch_stats'))

    def _ensure_flags(self):
        if not hasattr(self, '_flag'):
            self._flag = _train_flag(self.model)
            self._has_bn = self.state_ is not None and self.state_.batch_stats is not None

    # -- validation split ---------------------------------------------------

    def _split_validation(self, X0, Y):
        f = self.validation_fraction
        if f <= 0:
            return (X0, Y), None
        n = X0.shape[0]
        n_val = max(1, int(round(f * n)))
        if self.validation_split == 'tail':
            n_tr = n - n_val - self.validation_gap
            if n_tr < 1:
                raise ValueError("validation_fraction / validation_gap leave no training data.")
            return (X0[:n_tr], Y[:n_tr]), (X0[n - n_val:], Y[n - n_val:])
        if self.validation_split == 'random':
            perm = np.random.default_rng(self.seed).permutation(n)
            va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            return (X0[tr], Y[tr]), (X0[va], Y[va])
        raise ValueError("validation_split must be 'tail' or 'random'")

    def _batched_eval(self, X0, Y, chunk=1024):
        total, count = 0.0, 0
        for i in range(0, X0.shape[0], chunk):
            xb, yb = X0[i:i + chunk], Y[i:i + chunk]
            total += float(_eval_loss(self.state_, xb, yb, self.loss_fn, self.rollout,
                                      self._mode, self._flag, self._has_bn)) * xb.shape[0]
            count += xb.shape[0]
        return total / count

    # -- training -----------------------------------------------------------

    def _train(self, X0, Y, validation=None):
        """X0 (samples, *in), Y (samples, rollout, *out)."""
        if self.state_ is None:
            self._init_state(X0)
        self._ensure_flags()
        if validation is None:
            (X0, Y), validation = self._split_validation(X0, Y)

        n = X0.shape[0]
        bs = min(self.batch_size, n)
        n_batches = int(np.ceil(n / bs))
        self.history_, self.val_history_ = [], []
        best = (np.inf, None, None)
        wait = 0

        for epoch in range(self.epochs):
            self.key, k_perm, k_drop = jax.random.split(self.key, 3)
            perm = jax.random.permutation(k_perm, n)
            epoch_loss = 0.0
            for b in range(n_batches):
                idx = perm[b * bs:(b + 1) * bs]
                self.state_, loss = _train_step(
                    self.state_, X0[idx], Y[idx], jax.random.fold_in(k_drop, b),
                    self.loss_fn, self.rollout, self._mode, self._flag, self._has_bn)
                epoch_loss += float(loss) * idx.shape[0]
            self.history_.append(epoch_loss / n)

            if validation is not None:
                vloss = self._batched_eval(*validation)
                self.val_history_.append(vloss)
                if vloss < best[0] - self.min_delta:
                    best = (vloss, self.state_.params, self.state_.batch_stats)
                    self.best_epoch_ = epoch
                    wait = 0
                else:
                    wait += 1
                if self.verbose:
                    print(f"epoch {epoch + 1}: train {self.history_[-1]:.5g}  val {vloss:.5g}")
                if self.patience is not None and wait >= int(self.patience):
                    break
            elif self.verbose:
                print(f"epoch {epoch + 1}: train {self.history_[-1]:.5g}")

        if validation is not None and self.restore_best and best[1] is not None:
            self.state_ = self.state_.replace(params=best[1], batch_stats=best[2])
        return self

    # -- persistence --------------------------------------------------------

    def save(self, path):
        """Write the trained variables (params and BatchNorm statistics) to ``path``."""
        from flax import serialization
        if self.state_ is None:
            raise RuntimeError("Nothing to save: the model has not been fitted.")
        blob = serialization.to_bytes({'params': self.state_.params,
                                       'batch_stats': self.state_.batch_stats})
        with open(path, 'wb') as fh:
            fh.write(blob)

    def load(self, path, X_example):
        """
        Restore variables written by ``save``. ``X_example`` is any input batch
        of the right shape (it is used to build the parameter tree).
        """
        from flax import serialization
        self._init_state(jnp.asarray(X_example))
        template = {'params': self.state_.params, 'batch_stats': self.state_.batch_stats}
        with open(path, 'rb') as fh:
            restored = serialization.from_bytes(template, fh.read())
        self.state_ = self.state_.replace(params=restored['params'],
                                          batch_stats=restored['batch_stats'])
        return self

    def _infer(self, x):
        self._ensure_flags()
        return _infer(self.state_.params, self.state_.batch_stats, self.state_.apply_fn, x,
                      self._flag, self._has_bn)


# ---------------------------------------------------------------------------
# State -> state
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=['apply_fn', 'lead_time', 'flag', 'has_bn', 'window'])
def _rollout_predict(params, batch_stats, apply_fn, x0, lead_time, flag, has_bn, window):
    def step(carry, _):
        out, _ = _forward(apply_fn, params, batch_stats, carry, False, None, flag, has_bn)
        nxt = jnp.concatenate([carry[:, 1:], out[:, None]], axis=1) if window else out
        return nxt, out

    _, outs = jax.lax.scan(step, x0, jnp.arange(lead_time))
    return outs                                            # (lead, batch, ...)


class NeuralInverseModel(_FlaxTrainer, BaseIdentification):
    """
    Bring-your-own-architecture wrapper around any ``flax.linen.Module``.

    The network must map a state to a state of identical shape, since forecasts
    are produced by feeding the output back in. For predictors that differ from
    the target, use ``NeuralRegressor`` (and ``DirectForecaster`` for multi-lead
    forecasts without feedback).

    Parameters
    ----------
    custom_network : flax.linen.Module
        May contain Dropout and BatchNorm; see the module docstring for the
        ``train`` switch.
    optimizer : optax.GradientTransformation
        Learning-rate schedules, weight decay and gradient clipping are composed
        here (``optax.chain``, ``optax.adamw``, ...).
    loss_fn : callable (pred, target) -> scalar
        Defaults to 0.5 * MSE. For gridded data pass an area-weighted loss from
        ``nn.losses.make_loss`` -- unweighted MSE optimises for the poles.
    rollout : int
        Number of steps unrolled during training, with gradients through the
        whole unrolled forecast. With ``rollout=1`` the model never sees its own
        output during training, so a one-step bias compounds freely at forecast
        time. Values of 2-8 are the usual range; measure rather than assume.
    assume_contiguous : bool
        With ``rollout > 1`` the multi-step targets are taken by walking forward
        through ``X_t1``, which must then be the one-step shift of a single
        contiguous trajectory. For segmented data use ``fit_series``.

    Keyword-only training options (all models)
    ------------------------------------------
    validation_fraction : float
        Share of the training pairs held out to monitor generalisation.
    validation_split : {'tail', 'random'}
        'tail' (default) holds out the most recent pairs, the honest choice for
        time series; 'random' for exchangeable samples.
    validation_gap : int
        Pairs discarded between the training part and a 'tail' validation set,
        so autocorrelation does not leak across the boundary.
    patience : int, optional
        Stop when the validation loss has not improved by ``min_delta`` for this
        many epochs.
    restore_best : bool
        Restore the parameters of the best validation epoch (default True).

    Attributes
    ----------
    history_, val_history_ : list of float
        Mean training / validation loss per epoch.
    best_epoch_ : int
    """

    _mode = 'state'

    def __init__(self, custom_network, optimizer, loss_fn=None, epochs=100, batch_size=32,
                 seed=42, rollout=1, assume_contiguous=True, **training):
        super().__init__(custom_network, optimizer, loss_fn=loss_fn, epochs=epochs,
                         batch_size=batch_size, seed=seed, rollout=rollout, **training)
        self.assume_contiguous = assume_contiguous

    def _build_targets(self, X_t0, X_t1):
        """Returns (X0, Y) with Y shaped (samples, rollout, *feature_dims)."""
        if self.rollout == 1:
            return X_t0, X_t1[:, None, ...]
        if not self.assume_contiguous:
            raise ValueError("rollout > 1 requires contiguous data; use fit_series().")
        n = X_t1.shape[0]
        valid = n - self.rollout + 1
        if valid <= 0:
            raise ValueError(
                f"rollout={self.rollout} needs at least {self.rollout} samples, got {n}.")
        idx = jnp.arange(valid)[:, None] + jnp.arange(self.rollout)[None, :]
        return X_t0[:valid], X_t1[idx]

    def fit(self, X_t0, X_t1, validation_data=None):
        X_t0, X_t1 = jnp.asarray(X_t0), jnp.asarray(X_t1)
        X0, Y = self._build_targets(X_t0, X_t1)
        val = None
        if validation_data is not None:
            val = self._build_targets(jnp.asarray(validation_data[0]),
                                      jnp.asarray(validation_data[1]))
        return self._train(X0, Y, val)

    def fit_trajectory(self, X):
        """Fit from a single contiguous trajectory, forming the lag-1 pairs internally."""
        X = jnp.asarray(X)
        return self.fit(X[:-1], X[1:])

    def fit_series(self, X, lag=1, segment_ids=None, time_steps=None):
        """
        Fit from a record split into segments (members, seasons) or with gaps.

        Multi-step rollout targets are formed only from chains of samples that
        are exactly ``lag`` apart inside one segment.
        """
        from ..pipeline import make_lagged_pairs
        X = jnp.asarray(X)
        n = X.shape[0]
        steps = np.arange(n) if time_steps is None else np.asarray(time_steps)
        idx = jnp.arange(n)[:, None].astype(float)
        I0, I1, _, _ = make_lagged_pairs(idx, lag, segment_ids, steps)
        i0 = np.asarray(I0[:, 0]).astype(int)
        i1 = np.asarray(I1[:, 0]).astype(int)
        if self.rollout == 1:
            return self._train(X[i0], X[i1][:, None])
        nxt = dict(zip(i0.tolist(), i1.tolist()))
        starts, chains = [], []
        for s in i0.tolist():
            chain, cur = [], s
            for _ in range(self.rollout):
                cur = nxt.get(cur)
                if cur is None:
                    break
                chain.append(cur)
            if len(chain) == self.rollout:
                starts.append(s)
                chains.append(chain)
        if not starts:
            raise ValueError(f"No chains of {self.rollout} consecutive steps found.")
        return self._train(X[np.array(starts)], X[np.array(chains)])

    def predict(self, X_init, lead_time):
        X_init = jnp.asarray(X_init)
        if X_init.ndim == 1:
            X_init = X_init.reshape(1, -1)
        self._ensure_flags()
        outs = _rollout_predict(self.state_.params, self.state_.batch_stats,
                                self.state_.apply_fn, X_init, int(lead_time),
                                self._flag, self._has_bn, False)
        return outs[-1]

    def forecast_trajectory(self, X_init, n_steps):
        """Return every intermediate state, (n_steps, batch, ...)."""
        X_init = jnp.asarray(X_init)
        if X_init.ndim == 1:
            X_init = X_init.reshape(1, -1)
        self._ensure_flags()
        return _rollout_predict(self.state_.params, self.state_.batch_stats,
                                self.state_.apply_fn, X_init, int(n_steps),
                                self._flag, self._has_bn, False)


class WindowedNeuralInverseModel(NeuralInverseModel):
    """
    Sequence-to-one variant for architectures that need history (LSTM, ConvLSTM,
    temporal convolutions, transformers over time).

    The network maps ``(batch, window, *spatial)`` to ``(batch, *spatial)``: given
    the last `window` states it predicts the next one. Autoregression keeps a
    sliding window as the carry, appending each prediction and dropping the
    oldest state. ``fit_trajectory`` builds the windows from a contiguous record.
    """

    _mode = 'window'

    def __init__(self, custom_network, optimizer, window, loss_fn=None, epochs=100,
                 batch_size=32, seed=42, rollout=1, **training):
        super().__init__(custom_network, optimizer, loss_fn=loss_fn, epochs=epochs,
                         batch_size=batch_size, seed=seed, rollout=rollout,
                         assume_contiguous=True, **training)
        self.window = int(window)

    def fit_trajectory(self, X):
        """X is ``(samples, *spatial)``; windows and targets are formed internally."""
        from ..preprocessing import LaggedEmbedder

        X = jnp.asarray(X)
        windows = LaggedEmbedder(self.window, flatten=False).transform(X[:-1])
        targets = X[self.window:]
        n = min(windows.shape[0], targets.shape[0])
        return self.fit(windows[:n], targets[:n])

    def fit(self, X_windows, X_next, validation_data=None):
        X_windows, X_next = jnp.asarray(X_windows), jnp.asarray(X_next)
        if X_windows.ndim < 3 or X_windows.shape[1] != self.window:
            raise ValueError(
                f"Expected windows of shape (samples, {self.window}, *spatial); "
                f"got {X_windows.shape}. Use fit_trajectory() to build them.")
        return super().fit(X_windows, X_next, validation_data)

    def fit_series(self, *args, **kwargs):
        raise NotImplementedError("Use fit_trajectory() for each contiguous segment, "
                                  "or build windows yourself and call fit().")

    def predict(self, X_window, lead_time):
        """`X_window` is ``(batch, window, *spatial)``; returns the state at `lead_time`."""
        X_window = jnp.asarray(X_window)
        if X_window.shape[1] != self.window:
            raise ValueError(
                f"Expected a window of length {self.window}, got {X_window.shape[1]}.")
        self._ensure_flags()
        outs = _rollout_predict(self.state_.params, self.state_.batch_stats,
                                self.state_.apply_fn, X_window, int(lead_time),
                                self._flag, self._has_bn, True)
        return outs[-1]

    def forecast_trajectory(self, X_window, n_steps):
        X_window = jnp.asarray(X_window)
        self._ensure_flags()
        return _rollout_predict(self.state_.params, self.state_.batch_stats,
                                self.state_.apply_fn, X_window, int(n_steps),
                                self._flag, self._has_bn, True)


# ---------------------------------------------------------------------------
# Predictors -> target
# ---------------------------------------------------------------------------

class NeuralRegressor(_FlaxTrainer):
    """
    Any ``flax.linen.Module`` as a supervised regressor, ``X -> Y``.

    Input and output shapes are independent: SST and OLR channels in, rainfall
    out; a coarse grid in, a fine grid out (downscaling); a field in, an index
    out. There is no feedback loop, so it is also the building block for
    direct multi-lead forecasting (``identification.DirectForecaster`` trains
    one per lead).

    Same constructor and training options as ``NeuralInverseModel`` (minus
    ``rollout``), and the scikit-learn-style ``fit(X, Y)`` / ``predict(X)``, so
    it drops into ``experiment.cross_validate`` and the tuners like any other
    regressor.
    """

    _mode = 'regress'

    def __init__(self, network, optimizer, loss_fn=None, epochs=100, batch_size=32, seed=42,
                 **training):
        super().__init__(network, optimizer, loss_fn=loss_fn, epochs=epochs,
                         batch_size=batch_size, seed=seed, rollout=1, **training)

    def fit(self, X, Y, validation_data=None):
        X, Y = jnp.asarray(X), jnp.asarray(Y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must have the same number of samples.")
        val = None
        if validation_data is not None:
            val = (jnp.asarray(validation_data[0]), jnp.asarray(validation_data[1])[:, None])
        return self._train(X, Y[:, None], val)

    def predict(self, X, chunk=4096):
        X = jnp.asarray(X)
        outs = [self._infer(X[i:i + chunk]) for i in range(0, X.shape[0], chunk)]
        return jnp.concatenate(outs, axis=0)


__all__ = ["NeuralInverseModel", "WindowedNeuralInverseModel", "NeuralRegressor",
           "default_loss"]
