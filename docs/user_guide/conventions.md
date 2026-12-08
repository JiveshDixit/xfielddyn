<!-- xFieldDyn | Author: Jivesh Dixit -->

# Conventions

A few rules hold across the whole package. Knowing them makes the rest of the
API predictable.

## Axis 0 is time

Every array has samples (usually time) on axis 0 and feature structure after
it: `(time, features)` for indices or principal components, and
`(time, lat, lon)` or `(time, lat, lon, channels)` for fields. Preprocessing
flattens the trailing axes to 2-D for the arithmetic and restores the original
shape before returning, so the same transformer works on all of these.

```python
import numpy as np
import xfielddyn as xf

rng = np.random.default_rng(0)
field = rng.standard_normal((240, 10, 20, 2))          # (time, lat, lon, channels)
scaler = xf.StandardScaler()
scaled = scaler.fit_transform(field)
print(scaled.shape)                                    # (240, 10, 20, 2)
```

Data flowing through the pipelines is row-major, `(samples, features)` or
`(samples, spatial..., channels)`. Classical models that need column vectors,
such as the LIM, transpose internally.

## Fitted attributes end with an underscore

As in scikit-learn, anything learned from data has a trailing underscore
(`components_`, `explained_variance_ratio_`, `mean_`, `history_`), and `fit`
returns the estimator so calls can be chained.

```python
pca = xf.PCA(n_components=3).fit(field.reshape(240, -1))
print(pca.components_.shape, np.round(np.asarray(pca.explained_variance_ratio_), 3))
```

## Time steps

Anything time dependent (a harmonic seasonal cycle, a trend, a
cyclostationary operator, a lead-dependent climatology) needs to know where
each sample sits on the time axis. xFieldDyn calls these positions time steps:
integers counting samples from the start of the record. Gaps, repeats and
arbitrary order are allowed, so ensemble members sharing a date simply repeat
the step.

```python
X = rng.standard_normal((120, 5)) + np.cos(2 * np.pi * np.arange(120) / 12)[:, None]
keep = np.r_[0:50, 70:120]                     # a 20-month gap
det = xf.Detrender("harmonic", period=12)
anomalies = det.fit_transform(X[keep], time_steps=keep)
print(anomalies.shape)
```

With xarray input, {class}`~xfielddyn.XarrayLIMPipeline` works the steps out
from the time coordinate (see {class}`~xfielddyn.TimeAxis`), so you rarely
pass them by hand.

## Training pairs never straddle a gap

A dynamical model is trained on pairs (x(t), x(t + lag)).
{func}`~xfielddyn.make_lagged_pairs` builds them only where both ends exist
and belong to the same segment, so a pair never joins the end of one record to
the start of another.

```python
segments = np.repeat([0, 1], 60)                # two separate 60-month runs
X_t0, X_t1, t0_steps, t1_steps = xf.make_lagged_pairs(X, lag=1, segment_ids=segments)
print(X_t0.shape)                               # 118 pairs, not 119
```

It also returns the time step of each end of every pair, which
time-dependent preprocessors use.

Every model with a `fit(X_t0, X_t1)` method also has `fit_series(X, lag=...,
segment_ids=..., time_steps=...)`, which builds the pairs for you.

## Precision

JAX defaults to single precision. The linear methods (covariances, matrix
logarithms, eigendecompositions of non-normal operators) are more accurate in
double precision. Switch it on once, before creating any arrays:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Compilation

The numerical cores are compiled with `jax.jit`. Arguments that set array
shapes or loop lengths, such as the number of components or the forecast lead,
are static, so the first call with a new value compiles and later calls with
the same value reuse the compiled code. Expect the first fit or forecast in a
session to be slower than the rest.
