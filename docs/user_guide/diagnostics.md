<!-- xFieldDyn | Author: Jivesh Dixit -->

# Diagnostics

Filters, spectra, regression maps and predictability estimates, with the
significance tests each one needs.

```python
import numpy as np
import pandas as pd
import xarray as xr
import xfielddyn as xf

rng = np.random.default_rng(1)
```

## Filtering

{class}`~xfielddyn.LanczosFilter` is the usual choice for intraseasonal
bands; {class}`~xfielddyn.GaussianFilter` has no ringing but a gentler
roll-off; {class}`~xfielddyn.ButterworthFilter` runs a zero-phase recursive
filter through SciPy. Filters act along axis 0 and accept any trailing shape.

A daily series with a 45-day oscillation in red noise, bandpassed to 20-100
days:

```python
n = 3000
days = np.arange(n)
red = np.zeros(n)
for i in range(1, n):
    red[i] = 0.8 * red[i - 1] + rng.standard_normal()
series = np.sin(2 * np.pi * days / 45) + red

band = xf.LanczosFilter.from_periods((20, 100), n_weights=201, btype="band")
filtered = np.asarray(band.apply(series))
print("samples lost at each end:", band.edge_loss)
print("NaN count:", int(np.isnan(filtered).sum()))

freq, gain = band.response()                      # frequency response, for checking the band
print(round(float(gain[np.argmin(np.abs(freq - 1 / 45))]), 2))
```

By default the first and last `(n_weights - 1) / 2` values are NaN, the honest
result for a symmetric filter. A longer filter gives a sharper cutoff and
loses more of the record.

{func}`~xfielddyn.filter_time` applies the same filters to a `DataArray`,
taking the band in the units of the time coordinate (days for daily data) and
optionally interpolating across interior gaps first.

## Power and cross spectra

{func}`~xfielddyn.power_spectrum` is a segment-averaged (Welch) estimate.
Geophysical series are red, so peaks are tested against an AR(1) background
from {func}`~xfielddyn.red_noise_spectrum`, using the equivalent degrees of
freedom of the Welch estimate. It returns the null spectrum, its upper
confidence bound and the lag-1 autocorrelation it was built from:

```python
freq, power, dof = xf.power_spectrum(series, segment_length=512, return_dof=True)
background, upper, r1 = xf.red_noise_spectrum(series, freq, dof=dof, confidence=0.95)

peak = int(np.argmax(power / upper))
print(f"lag-1 autocorrelation {r1:.2f}, dof {dof:.0f}")
print(f"strongest peak above the 95% red-noise bound: {1 / freq[peak]:.0f} days")
```

The default `dof=2` in `red_noise_spectrum` is right only for a single raw
periodogram and makes the bound far too high for a segment-averaged spectrum,
so always pass the value from `power_spectrum`.

{func}`~xfielddyn.cross_spectrum` returns the cross spectrum, squared
coherence with its significance threshold, and phase:

```python
lagged = np.roll(series, 5) + rng.standard_normal(n)
cs = xf.cross_spectrum(series, lagged, segment_length=512)
k = int(np.argmin(np.abs(cs["frequency"] - 1 / 45)))
print(f"coherence {cs['coherence'][k]:.2f} (threshold {cs['coherence_threshold']:.2f})")
```

## Wavenumber-frequency spectra

{func}`~xfielddyn.wheeler_kiladis` computes the zonal wavenumber-frequency
spectrum of Wheeler and Kiladis (1999) for components symmetric and
antisymmetric about the equator, together with the smoothed red background
and the ratio of the two. The test field has an eastward wavenumber-2
disturbance with a 40-day period:

```python
n_days = 1460
lat = np.arange(-15.0, 15.1, 2.5)
lon = np.arange(0.0, 360.0, 5.0)
t = np.arange(n_days)[:, None, None]
wave = np.cos(2 * np.deg2rad(lon)[None, None, :] - 2 * np.pi * t / 40) \
    * np.exp(-(lat[None, :, None] / 10) ** 2)
olr_like = wave + rng.standard_normal((n_days, lat.size, lon.size))

wk = xf.wheeler_kiladis(olr_like, lat)
f, kx, ratio = (np.asarray(wk[key]) for key in ("frequency", "wavenumber", "ratio_sym"))
positive = f > 0
i, j = np.unravel_index(np.argmax(ratio[positive]), ratio[positive].shape)
print(f"peak at wavenumber {kx[j]:+.0f}, period {1 / f[positive][i]:.0f} days")
```

Positive wavenumbers are eastward. The 96-day segments of the original method
resolve frequency in steps of 1/96 cycles per day, so the 40-day wave lands in
the nearest bin. {func}`~xfielddyn.dispersion_curves` gives the Matsuno
shallow-water curves (Kelvin, equatorial Rossby, mixed Rossby-gravity and
inertia-gravity waves) for overplotting.

## Regression maps and field significance

{func}`~xfielddyn.regression_map` regresses every grid point on an index and
tests each correlation with a Bretherton et al. (1999) effective sample size
that accounts for the autocorrelation of both the index and that point. The
test field responds to the index in one box only:

```python
n_time = 480
index = np.zeros(n_time)
for i in range(1, n_time):
    index[i] = 0.7 * index[i - 1] + rng.standard_normal()

field = rng.standard_normal((n_time, 20, 40))
field[:, 5:10, 10:20] += 0.4 * index[:, None, None]       # 50 responding points
for i in range(1, n_time):
    field[i] += 0.5 * field[i - 1]                         # make the noise red

maps = xf.regression_map(field, index, standardize_index=True)
print(sorted(maps))
print("points with p < 0.05:", int((maps["p_value"] < 0.05).sum()))
```

With 800 grid points, about 5% pass at p < 0.05 by chance alone. Controlling
the false discovery rate (Benjamini and Hochberg 1995; Wilks 2016) keeps the
map honest:

```python
fdr = xf.fdr_significance(maps["p_value"], alpha_global=0.05)
print("field significant:", fdr["field_significant"])
print("points surviving FDR:", int(fdr["significant"].sum()))
```

For spatially correlated fields the default `alpha_fdr = 2 * alpha_global`
holds the global false-alarm rate near `alpha_global` (Wilks 2016). For
independent tests pass `alpha_fdr=alpha_global`.
{func}`~xfielddyn.multiple_regression_map` regresses on several indices at
once.

## Hovmoller diagrams

{func}`~xfielddyn.hovmoller` averages a latitude band, removes the
climatology and filters in time, in that order. Removing the annual cycle
before filtering matters: a filter applied to data that still contain it leaks
the cycle into the band.

```python
time = pd.date_range("2000-01-01", periods=n_days, freq="D")
seasonal = 5 * np.cos(2 * np.pi * np.arange(n_days) / 365.25)[:, None, None]
da = xr.DataArray(olr_like + seasonal, dims=("time", "lat", "lon"),
                  coords={"time": time, "lat": lat, "lon": lon})

hov = xf.hovmoller(da, lat_bounds=(-10, 10), filter_kind="lanczos",
                   periods=(20, 100), btype="band", n_weights=201)
print(hov.dims, hov.shape)
```

## Predictability limits with NLLE

{class}`~xfielddyn.NLLEAnalysis` estimates the predictability limit of a 1-D
index with the nonlinear local Lyapunov exponent method: it follows how fast
initially close analogues in a delay embedding diverge, and reports the lead
at which the mean error growth saturates. The defaults follow a published
monthly PDO setup and need about 45 years of data.

```python
monthly = np.zeros(720)
for i in range(1, 720):
    monthly[i] = 0.95 * monthly[i - 1] + rng.standard_normal()

nlle = xf.NLLEAnalysis().fit(monthly)
print(f"predictability limit: {nlle.predictability_limit_years_:.1f} years")
print("embedding dimension and delay:", nlle.m_, nlle.tau_e_)
```

The growth curve (`nlle.growth_curve_`) and its saturation level are kept for
plotting, and {func}`~xfielddyn.eof_index` builds a standardised EOF-1 index
from a gridded field to feed in.
