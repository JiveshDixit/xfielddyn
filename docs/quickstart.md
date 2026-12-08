<!-- xFieldDyn | Author: Jivesh Dixit -->

# Getting started

This page fits a linear inverse model (LIM) to a labelled sea surface
temperature field, makes a forecast and checks it against simple baselines.
The field is synthetic, built from three known modes, so you can run the page
as it stands and see whether the model recovers them.

## A synthetic field

The field is a monthly record on a tropical Pacific grid. It contains a
seasonal cycle, an oscillating pair of patterns with a 48-month period (a toy
ENSO), a slower red-noise dipole and white noise.

```python
import numpy as np
import pandas as pd
import xarray as xr
import xfielddyn as xf

rng = np.random.default_rng(42)
time = pd.date_range("1960-01-01", periods=720, freq="MS")
lat = np.arange(-20.0, 20.1, 2.5)
lon = np.arange(120.0, 280.1, 5.0)
LAT, LON = np.meshgrid(lat, lon, indexing="ij")

east = np.exp(-(LAT / 10) ** 2 - ((LON - 240) / 30) ** 2)
west = np.exp(-(LAT / 10) ** 2 - ((LON - 170) / 30) ** 2)
dipole = np.sin(np.deg2rad(4.5 * LAT)) * np.exp(-((LON - 200) / 60) ** 2)

# Damped rotation (period 48 months, e-folding about 33 months) plus an AR(1) mode
a, w = 0.97, 2 * np.pi / 48
A = np.zeros((3, 3))
A[:2, :2] = a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
A[2, 2] = 0.9
z = np.zeros((time.size, 3))
for t in range(1, time.size):
    z[t] = A @ z[t - 1] + 0.3 * rng.standard_normal(3)

season = 1.5 * np.cos(2 * np.pi * (time.month.values - 3) / 12)
values = (27.0 + season[:, None, None] * np.cos(np.deg2rad(LAT))
          + np.einsum("tk,kij->tij", z, np.stack([east, west, dipole]))
          + 0.3 * rng.standard_normal((time.size, lat.size, lon.size)))

sst = xr.DataArray(values, coords={"time": time, "lat": lat, "lon": lon},
                   dims=("time", "lat", "lon"), name="sst", attrs={"units": "degC"})
```

## Fit and forecast

A {class}`~xfielddyn.LIMPipeline` chains preprocessing, a decomposition and a
dynamical model. Here a harmonic {class}`~xfielddyn.Detrender` removes the
seasonal cycle, {class}`~xfielddyn.PCA` keeps the three leading EOFs and a
{class}`~xfielddyn.LinearInverseModel` is fitted on one-month pairs of their
principal components.

{class}`~xfielddyn.XarrayLIMPipeline` handles the labelled data: it stacks the
grid, applies sqrt(cos(latitude)) weighting, works out each sample's position
on the time axis (which the harmonic fit needs) and restores coordinates on
the way out.

```python
pipe = xf.LIMPipeline(
    xf.PCA(n_components=3),
    xf.LinearInverseModel(tau=1.0),
    preprocessors=[xf.Detrender("harmonic", period=12)],
)

model = xf.XarrayLIMPipeline(pipe).fit(
    sst.isel(time=slice(None, -1)),     # states at t
    sst.isel(time=slice(1, None)),      # states at t + 1 month
)

forecast = model.predict(sst.isel(time=-1), lead_times=[1, 3, 6])
print(forecast.dims, forecast.shape)
```

The forecast is a `DataArray` with a `lead_time` dimension. It is in the
original units with the seasonal cycle added back for each target month,
because the detrender is undone at the forecast's valid time.

## What the model learned

The fitted operator is in `pipe.ident`. Its eigenmodes (principal oscillation
patterns) give each mode's e-folding decay time and period, in months here
because `tau` was one month.

```python
modes = pipe.ident.eigenmodes()
order = modes["order"]                       # slowest decay first
print("decay time:", np.round(np.asarray(modes["decay_time"])[order], 1))
print("period:    ", np.round(np.asarray(modes["period"])[order], 1))
```

The model finds an oscillating pair with a period near 45 months and decay
time near 27 months, and a non-oscillating mode (infinite period) decaying in
about 9 months. The true values are 48, 33 and 9.5 months; the remaining
difference comes from noise in the three EOFs.

## Is it any good?

A forecast is only useful if it beats persistence and climatology on data it
was not trained on. {func}`~xfielddyn.compare_models` cross-validates several
models on identical folds and reports pooled skill with block-bootstrap
confidence intervals and a Diebold-Mariano test against a reference.

To keep the example quick it works on the leading principal components of the
anomalies. Fitting the EOFs on the whole record, as here, leaks a little
information into the test folds. For a final assessment put the PCA inside
each model, as the [evaluation guide](user_guide/evaluation.md) shows.

```python
anom = xf.seasonal_anomaly(sst, period=12)
pcs = np.asarray(xf.PCA(n_components=3).fit_transform(
    anom.values.reshape(anom.sizes["time"], -1)))

result = xf.compare_models(
    {
        "persistence": {"model": xf.PersistenceForecaster},
        "damped persistence": {"model": xf.DampedPersistenceForecaster},
        "LIM": {"model": xf.LinearInverseModel},
    },
    pcs,
    task="forecast",
    leads=[1, 3, 6],
    splitter=xf.BlockTimeSeriesSplit(5, gap=xf.suggest_gap(pcs)),
    metric="rmse",
    reference="persistence",
)

print(result.table[["model", "lead", "value", "ci_low", "ci_high",
                    "skill_vs_ref", "dm_p"]].round(3).to_string(index=False))
```

`skill_vs_ref` is 1 - RMSE / RMSE(persistence), so positive values mean the
model beats persistence. The LIM's advantage grows with lead time, and
`dm_p` gives the p-value of the Diebold-Mariano test for equal accuracy.

## Where next

- [Conventions](user_guide/conventions.md): array layout, time steps and
  precision, which apply to everything else.
- [Linear inverse models](user_guide/lim.md): optimal growth, the tau test,
  stochastic integration and the cyclostationary LIM.
- [Machine-learning forecasters](user_guide/machine_learning.md): random
  forests, gradient boosting and Flax networks behind the same interface.
- [Evaluation](user_guide/evaluation.md): splits, ablation, tuning and nested
  cross-validation.
