# xFieldDyn
# Author: Jivesh Dixit
"""
Loss functions for spatial climate models.

Unweighted MSE on a latitude-longitude grid optimises for the poles. A 1-degree
cell at 60N covers half the area of one at the equator and a twentieth at 87N, so
plain averaging over grid points hands most of the gradient to the smallest cells
in the domain. Every operational verification standard area-weights; training
should too, or the model is being optimised against a different objective than
the one it is scored on.

Note the weighting exponent differs from the one used before an EOF calculation.
A loss is an area *average* of squared error, so the weight is cos(phi). The
pre-EOF weight is sqrt(cos(phi)), because there the weight is applied to the
field itself and gets squared by the covariance.
"""

import jax.numpy as jnp
import numpy as np
import optax


def latitude_weights(lat, lat_axis=1, ndim=4, dtype=jnp.float32, normalize=True):
    """cos(phi) weights shaped to broadcast against a (batch, lat, lon, channels) array."""
    w = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    w = np.clip(w, 1e-6, None)
    if normalize:
        w = w / w.mean()
    shape = [1] * ndim
    shape[lat_axis] = w.size
    return jnp.asarray(w.reshape(shape), dtype=dtype)


def weighted_mse(pred, target, weights=None):
    """Area-weighted mean squared error."""
    err = (pred - target) ** 2
    if weights is None:
        return jnp.mean(err)
    return jnp.sum(err * weights) / jnp.sum(jnp.broadcast_to(weights, err.shape))


def weighted_mae(pred, target, weights=None):
    """Area-weighted mean absolute error. More tolerant of extremes than MSE."""
    err = jnp.abs(pred - target)
    if weights is None:
        return jnp.mean(err)
    return jnp.sum(err * weights) / jnp.sum(jnp.broadcast_to(weights, err.shape))


def weighted_huber(pred, target, weights=None, delta=1.0):
    """
    Huber loss -- quadratic near zero, linear in the tails.

    Useful for precipitation and OLR, where a handful of extreme events would
    otherwise dominate the gradient and drag the model toward smoothing
    everything else.
    """
    err = optax.huber_loss(pred, target, delta=delta)
    if weights is None:
        return jnp.mean(err)
    return jnp.sum(err * weights) / jnp.sum(jnp.broadcast_to(weights, err.shape))


def variance_penalised_mse(pred, target, weights=None, alpha=0.1):
    """
    Weighted MSE plus a penalty on under-dispersion.

    Deterministic models trained on MSE alone converge toward the conditional
    mean and progressively blur -- the forecast keeps a decent correlation while
    losing amplitude, which is exactly the failure mode that makes long
    autoregressive rollouts fade to climatology. Penalising the mismatch in
    spatial variance pushes back on that directly.

    `alpha` around 0.1 is a reasonable starting point; too large and the model
    starts fabricating small-scale noise to hit the variance target.
    """
    base = weighted_mse(pred, target, weights)
    axes = tuple(range(1, pred.ndim))
    var_p = jnp.var(pred, axis=axes)
    var_t = jnp.var(target, axis=axes)
    return base + alpha * jnp.mean((jnp.sqrt(var_p + 1e-8) - jnp.sqrt(var_t + 1e-8)) ** 2)


def make_loss(kind='mse', lat=None, lat_axis=1, ndim=4, **kwargs):
    """
    Build a ``(pred, target) -> scalar`` loss ready to hand to
    ``NeuralInverseModel(loss_fn=...)``.

    Example
    -------
    ``make_loss('mse', lat=da.lat.values)`` for a (batch, lat, lon, channel) model.
    """
    weights = None if lat is None else latitude_weights(lat, lat_axis, ndim)

    fns = {
        'mse': weighted_mse,
        'mae': weighted_mae,
        'huber': weighted_huber,
        'variance_penalised_mse': variance_penalised_mse,
    }
    if kind not in fns:
        raise ValueError(f"Unknown loss {kind!r}; choose from {sorted(fns)}.")
    fn = fns[kind]

    def loss(pred, target):
        return fn(pred, target, weights, **kwargs)

    loss.__name__ = f"{kind}_loss"
    return loss


__all__ = ["latitude_weights", "weighted_mse", "weighted_mae", "weighted_huber",
           "variance_penalised_mse", "make_loss"]
