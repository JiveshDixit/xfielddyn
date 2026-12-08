<!-- xFieldDyn | Author: Jivesh Dixit -->

# Working with xarray

The estimators work on plain arrays. The wrappers in this section move
labelled `xarray.DataArray` objects in and out of them: they stack the grid,
drop missing points, apply area weights, keep track of time and put
coordinates and attributes back on the results.

The examples use a small ensemble of a red-noise pattern with a masked
region:

```python
import numpy as np
import pandas as pd
import xarray as xr
import xfielddyn as xf

rng = np.random.default_rng(2)
time = pd.date_range("1980-01-01", periods=240, freq="MS")
lat = np.arange(-30.0, 30.1, 5.0)
lon = np.arange(0.0, 360.0, 10.0)
LAT, LON = np.meshgrid(lat, lon, indexing="ij")
pattern = np.cos(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON))

z = np.zeros((4, 240))
for m in range(4):
    for t in range(1, 240):
        z[m, t] = 0.9 * z[m, t - 1] + rng.standard_normal()

values = z[:, :, None, None] * pattern + 0.3 * rng.standard_normal((4, 240, lat.size, lon.size))
da = xr.DataArray(values, dims=("member", "time", "lat", "lon"), name="t2m",
                  coords={"member": np.arange(4), "time": time, "lat": lat, "lon": lon})

land = (LON > 100) & (LON < 140) & (np.abs(LAT) < 10)
da = da.where(~land)                                   # NaN over a "continent"
```

## Fitting a pipeline on labelled data

{class}`~xfielddyn.XarrayLIMPipeline` wraps any pipeline. Ensemble members
are pooled as extra samples with `ensemble_dim`; members at the same date
share a time step, and pairs are formed within each member.

```python
pipe = xf.LIMPipeline(xf.PCA(n_components=3), xf.LinearInverseModel(tau=1.0))
model = xf.XarrayLIMPipeline(pipe).fit(
    da.isel(time=slice(None, -1)),
    da.isel(time=slice(1, None)),
    ensemble_dim="member",
)

forecast = model.predict(da.isel(time=-1), lead_times=[1, 2])
print(forecast.dims, forecast.shape)
print("NaN points per map:", int(forecast.isel(member=0, lead_time=0).isnull().sum()))
```

Options of note on `fit`:

`spatial_dims`
: the dimensions to stack into features, `("lat", "lon")` by default.

`latitude_weighting`
: multiply by sqrt(cos(latitude)) before the decomposition and divide it out
  of the forecasts. On by default in flattened mode.

`flatten_spatial`
: `True` (default) stacks the grid into one feature axis for PCA and LIM;
  `False` keeps `(samples, lat, lon, 1)` for convolutional networks (below).

## Missing values

A grid point is used only if it is finite at every time and member of both
the `t0` and `t1` fields, so land, sea ice or a station gap simply drops out
and comes back as NaN in the forecast. At forecast time a missing value at a
point that was used in training raises an error, or is treated as zero
anomaly with `nan_policy="zero"`:

```python
init = da.isel(time=-1, member=0).copy()
init[0, 0] = np.nan
try:
    model.predict(init, lead_times=[1])
except ValueError as err:
    print(err)

print(model.predict(init, lead_times=[1], nan_policy="zero").shape)
```

## Time coordinates

When the time coordinate is datetime-like (NumPy or cftime) or numeric, the
wrapper gives every sample its position on the time axis, which a harmonic
{class}`~xfielddyn.Detrender` or other time-dependent step needs.
{class}`~xfielddyn.TimeAxis` does the conversion: monthly data become months
since the start, whatever the month lengths, and daily data become days.

```python
axis = xf.TimeAxis().fit(time)
print(axis.steps(time[[0, 1, 13]]))                   # months 0, 1 and 13
```

The initial time of a forecast is read from the scalar `time` coordinate that
`.isel(time=i)` leaves on the initial field, so the seasonal cycle is added
back at the right valid times.

## Spatial models

With `flatten_spatial=False` the grid is kept and a channel axis added, which
is what a convolutional network inside a {class}`~xfielddyn.DirectPipeline`
expects. Area weighting is off by default in this mode; put it in the loss
instead with {func}`~xfielddyn.nn.make_loss`. Networks cannot take NaNs, so
fill missing points first.

```python
import flax.linen as nn
import optax

class SmallCNN(nn.Module):
    @nn.compact
    def __call__(self, x):
        return x + nn.Conv(1, (3, 3))(nn.relu(nn.Conv(8, (3, 3))(x)))

filled = da.isel(member=0).fillna(0.0)
cnn = xf.XarrayLIMPipeline(
    xf.DirectPipeline(xf.NeuralInverseModel(SmallCNN(), optax.adam(1e-3), epochs=3))
).fit(filled.isel(time=slice(None, -1)), filled.isel(time=slice(1, None)), flatten_spatial=False)

print(cnn.predict(filled.isel(time=-1), lead_times=[1, 3]).dims)
```

## Stacking by hand

{class}`~xfielddyn.FieldStacker` does the stacking, masking and weighting on
its own, for use with any estimator, and turns arrays of patterns back into
labelled maps:

```python
stacker = xf.FieldStacker(spatial_dims=("lat", "lon"))
X = np.asarray(stacker.fit_transform(da.isel(member=0)))          # (time, valid points)
eofs = xf.PCA(n_components=2).fit(X).components_
maps = stacker.to_dataarray(np.asarray(eofs))
print(X.shape, maps.dims, maps.shape)
```

## Several fields at once

{class}`~xfielddyn.XarrayMultiField` routes the variables of a `Dataset`
into {class}`~xfielddyn.CombinedEOF` (any number of fields, RMM style) or
{class}`~xfielddyn.MaximumCovarianceAnalysis` (exactly two):

```python
ds = xr.Dataset({"olr": 20 * da.isel(member=0),
                 "u850": 3 * da.isel(member=0).roll(lon=3)})

joint = xf.XarrayMultiField(xf.CombinedEOF(n_components=2)).fit(ds, ["olr", "u850"])
pcs = joint.normalized_pcs(ds)
print(np.shape(pcs), [p.dims for p in joint.patterns()])
```
