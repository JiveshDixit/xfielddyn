<!-- xFieldDyn | Author: Jivesh Dixit -->

# Preprocessing

Most climate analyses start by removing what is not of interest (the
seasonal cycle, trends, model drift) and putting the remaining anomalies on a
common footing (area weights, scaling). Every transformer here has
`fit` / `transform` / `inverse_transform`, accepts any number of trailing
feature axes and handles missing values.

The examples use one synthetic monthly field:

```python
import numpy as np
import xfielddyn as xf

rng = np.random.default_rng(1)
n_time, n_lat, n_lon = 360, 12, 24
lat = np.linspace(-55, 55, n_lat)
t = np.arange(n_time)

cycle = 3 * np.cos(2 * np.pi * t / 12)[:, None, None] * np.cos(np.deg2rad(lat))[None, :, None]
trend = 0.002 * t[:, None, None]
field = 15 + cycle + trend + rng.standard_normal((n_time, n_lat, n_lon))
field[100:103, 3, 5] = np.nan                     # a short gap at one grid point
```

## Seasonal cycle and trend

{class}`~xfielddyn.Detrender` removes, from every grid point independently,
the time mean (`"mean"`), a linear trend (`"linear"`) or the mean plus
harmonics of a period (`"harmonic"`, optionally with a trend). Three harmonics
of a 12-month period is the usual seasonal-cycle removal for monthly data.

```python
det = xf.Detrender("harmonic", period=12, n_harmonics=3, include_trend=True)
anom = np.asarray(det.fit_transform(field))
print(anom.shape, np.isnan(anom).sum())          # shape kept, the gap stays NaN
print(round(float(np.nanstd(anom)), 2))          # close to 1, the noise level
```

Each grid point is fitted on its own finite samples, so a gap at one point
does not affect any other. Because the fit is a function of time, applying it
to other dates needs their time steps. For a block that continues the record,
give its first step:

```python
future = 15 + 0.002 * np.arange(360, 372)[:, None, None] + np.zeros((12, n_lat, n_lon))
print(np.asarray(det.transform(future, start_time_step=360)).shape)
```

`inverse_transform` adds the fitted component back, which is how a pipeline
returns forecasts in physical units.

## Area weighting

On a regular latitude-longitude grid a high-latitude cell covers less area
than an equatorial one, but contributes as much variance. Weighting by
sqrt(cos(latitude)) before an EOF analysis makes each cell's contribution to
the covariance proportional to its area.

```python
weighter = xf.AreaWeighter(lat=lat, lat_axis=1)
weighted = weighter.fit_transform(anom)
restored = weighter.inverse_transform(weighted)
print(np.allclose(np.asarray(restored), anom, equal_nan=True))
```

## Scaling

Four scalers cover the usual needs, and every one can compute its statistics
per feature (each grid point and channel), per channel (one value per
variable, across the grid) or globally:

| Scaler | Centre | Scale | Use |
|---|---|---|---|
| {class}`~xfielddyn.StandardScaler` | mean | standard deviation | default for most models |
| {class}`~xfielddyn.MinMaxScaler` | minimum | range | bounded inputs, e.g. for sigmoid outputs |
| {class}`~xfielddyn.PercentileScaler` | 1st percentile | 1st to 99th percentile range | heavy-tailed fields such as precipitation |
| {class}`~xfielddyn.RobustScaler` | median | interquartile range | outliers |

```python
two_vars = np.stack([anom, 50 * anom], axis=-1)   # (time, lat, lon, 2 channels)

per_point = xf.StandardScaler(per="feature").fit(two_vars)
per_var = xf.StandardScaler(per="channel").fit(two_vars)
print(np.asarray(per_point.std_).shape, np.asarray(per_var.std_).shape)   # (576,) and (2,)
```

Per-channel scaling keeps the spatial structure of each variable (a grid point
with large variance stays large) while bringing variables in different units
to the same order. It is usually what a CNN wants.

{func}`~xfielddyn.make_scaler` builds a fresh scaler from a name, a
`(name, options)` pair or an existing instance. The experiment functions use it
to refit a scaler inside every cross-validation fold.

```python
s = xf.make_scaler(("percentile", {"lower": 5, "upper": 95, "per": "channel"}))
print(type(s).__name__, s.lower, s.upper)
```

## Hindcast climatology

Initialised predictions drift from the observed climate towards the model's
own, so their climatology depends on lead time and often on start month.
{class}`~xfielddyn.HindcastClimatology` removes the mean over all start dates
at each lead, separately for each group of start dates. The input layout is
`(n_init, n_lead, features...)`.

```python
n_init, n_lead = 30, 6
drift = np.linspace(0, 1.5, n_lead)[None, :, None]            # grows with lead
hindcast = drift + rng.standard_normal((n_init, n_lead, 40))
start_month = np.tile([5, 11], n_init // 2)                    # May and November starts

clim = xf.HindcastClimatology(cross_validate=True)
hindcast_anom = np.asarray(clim.fit_transform(hindcast, groups=start_month))
print(np.round(hindcast_anom.mean(axis=(0, 2)), 3) + 0.0)     # drift removed at every lead
```

With `cross_validate=True` each start date's anomaly is taken against a
climatology that leaves that start date out. Use it whenever the anomalies
feed a skill estimate; an in-sample climatology contains the verifying
forecast itself and inflates skill for short hindcast sets.

## Lagged embedding

{class}`~xfielddyn.LaggedEmbedder` stacks windows of consecutive states, for
extended EOFs (`flatten=True`) or for sequence models such as an LSTM or
ConvLSTM (`flatten=False`).

```python
emb = xf.LaggedEmbedder(window=6)
windows = np.asarray(emb.fit_transform(anom[:, :4, :4]))
print(windows.shape)                                   # (355, 6, 4, 4)
```
