<!-- xFieldDyn | Author: Jivesh Dixit -->

# Decompositions

Decompositions reduce a field with thousands of grid points to a few
patterns and their time series. They take `(samples, features)` input; use
{class}`~xfielddyn.XarrayLIMPipeline` or {class}`~xfielddyn.FieldStacker` to
get there from a labelled grid (see [Working with xarray](xarray.md)), and
area-weight first ([Preprocessing](preprocessing.md)).

| Method | Class | Finds |
|---|---|---|
| EOF / PCA | {class}`~xfielddyn.PCA` | orthogonal patterns of maximum variance |
| Rotated EOF | {class}`~xfielddyn.RotatedPCA` | simpler, more localised patterns (varimax) |
| Combined EOF | {class}`~xfielddyn.CombinedEOF` | joint modes of several fields, e.g. the RMM index |
| Extended EOF / MSSA | {class}`~xfielddyn.ExtendedEOF` | space-time patterns over a lag window |
| Complex (Hilbert) EOF | {class}`~xfielddyn.ComplexEOF` | propagating patterns with amplitude and phase |
| EOT | {class}`~xfielddyn.EmpiricalOrthogonalTeleconnection` | base points that explain most variance elsewhere |
| MCA | {class}`~xfielddyn.MaximumCovarianceAnalysis` | coupled patterns of maximum covariance between two fields |
| CCA | {class}`~xfielddyn.CanonicalCorrelationAnalysis` | coupled patterns of maximum correlation, and a regression forecast |

## EOFs and North's rule

The data here are three patterns with decreasing variance plus noise:

```python
import numpy as np
import xfielddyn as xf

rng = np.random.default_rng(3)
n_time, n_space = 500, 200
patterns = rng.standard_normal((3, n_space))
amplitudes = np.array([3.0, 2.0, 1.4])
signals = np.zeros((n_time, 3))
for t in range(1, n_time):                     # red-noise time series
    signals[t] = 0.7 * signals[t - 1] + rng.standard_normal(3)
X = (signals * amplitudes) @ patterns + 2.0 * rng.standard_normal((n_time, n_space))
```

North's rule of thumb asks whether each eigenvalue is separated from its
neighbours by more than its sampling error, about lambda * sqrt(2 / N). On
autocorrelated data N must be the effective number of independent samples, not
the record length; {func}`~xfielddyn.effective_dof_field` estimates it from the
field's own decorrelation time.

```python
n_eff = xf.effective_dof_field(X)
pca = xf.PCA(n_components=5).fit(X, compute_significance=True, effective_dof=n_eff)

print(f"effective samples: {n_eff:.0f} of {n_time}")
print("variance fraction:", np.round(np.asarray(pca.explained_variance_ratio_), 3))
print("distinct:         ", np.asarray(pca.modes_distinct_))
```

The last retained mode is also compared with the first discarded eigenvalue,
so a truncation that cuts through a degenerate pair is flagged. A pair of
modes that are not distinct from each other is not necessarily noise: a
propagating signal appears as two EOFs with nearly equal variance, as in the
[quick start](../quickstart.md).

`transform` gives raw principal components, whose variance is the
eigenvalue. `standardized_pcs` gives unit-variance PCs (scaled by the training
eigenvalues, so new data stay on the same scale), and `pattern_maps` gives the
matching patterns in physical units:

```python
pcs = np.asarray(pca.standardized_pcs(X))
reg = np.asarray(pca.pattern_maps("regression"))      # anomaly per 1 std of each PC
cor = np.asarray(pca.pattern_maps("correlation"))
print(pcs.std(axis=0).round(2), reg.shape, float(np.abs(cor).max()) <= 1.0)
```

Each EOF's sign is fixed so that its largest-magnitude loading is positive.
This is reproducible but arbitrary, so flip both the pattern and its PC if
another sign reads more naturally.

## Rotated EOFs

Varimax rotation of the leading EOFs trades orthogonality of the time series
for simpler, more localised patterns. Rotate a number of modes that North's
rule and a scree plot support; the result depends on that choice.

```python
reof = xf.RotatedPCA(n_components=3).fit(X)
print(np.round(np.asarray(reof.explained_variance_ratio_), 3))
print(reof.rotation_matrix_.shape)
```

## Combined EOFs

{class}`~xfielddyn.CombinedEOF` normalises each field, concatenates them and
decomposes them jointly. This is how the Wheeler-Hendon RMM index is built
from OLR and the 850 hPa and 200 hPa zonal winds. Without the normalisation
the result would be the EOF of whichever field has the larger units.

```python
olr_like = X[:, :120]
wind_like = 0.05 * X[:, 80:]                      # different units and grid
ceof = xf.CombinedEOF(n_components=2, normalization="std").fit([olr_like, wind_like])

rmm_like = np.asarray(ceof.normalized_pcs([olr_like, wind_like]))
maps = ceof.patterns_per_field()
print(rmm_like.shape, [m.shape for m in maps])
```

## Complex EOFs for propagating signals

An eastward-moving wave is split by ordinary EOF analysis into two modes in
quadrature. A complex EOF represents it as one mode with amplitude and phase
at each point, and the spatial phase gradient gives the direction of
propagation. Bandpass-filter first for anything broadband.

```python
x = np.linspace(0, 2 * np.pi, 48, endpoint=False)
t = np.arange(600)
wave = np.cos(2 * x[None, :] - 2 * np.pi * t[:, None] / 30)   # eastward, period 30
W = wave + 0.5 * rng.standard_normal(wave.shape)

cmode = xf.ComplexEOF(n_components=1).fit(W)
phase = np.unwrap(np.asarray(cmode.spatial_phase_)[0])
print(round(float(np.asarray(cmode.explained_variance_ratio_)[0]), 2))
print("phase decreases eastward:", bool(phase[-1] < phase[0]))

cycle = np.asarray(cmode.phase_composite(mode=0, n_phases=8))   # eight-phase life cycle
print(cycle.shape)
```

The time dependence is exp(+i omega t), so a disturbance moving toward
increasing x has spatial phase decreasing with x. Edges are handled by
extending each series with an autoregressive forecast before the Hilbert
transform (`edge="ar"`), which avoids the amplitude loss at the ends of the
record that plain FFT methods suffer from.

## Coupled patterns: MCA and CCA

Maximum covariance analysis finds pairs of patterns in two fields whose time
series covary most. Here the two fields share one signal:

```python
shared = rng.standard_normal(300)
left = 0.3 * shared[:, None] * rng.standard_normal(60) + rng.standard_normal((300, 60))
right = 0.3 * shared[:, None] * rng.standard_normal(30) + rng.standard_normal((300, 30))

mca = xf.MaximumCovarianceAnalysis(n_components=2).fit(left, right)
print("squared covariance fraction:", np.round(np.asarray(mca.squared_covariance_fraction_), 3))
print("permutation p-values:       ", mca.permutation_test(n_permutations=200, seed=0))
```

The permutation test shuffles one field in time, which destroys the coupling
but keeps each field's spatial structure. For autocorrelated data permute
blocks of a few decorrelation times with `block_length`, for example
`block_length=xf.suggest_gap(left)`; shuffling single samples assumes they are
independent and makes weak coupling look significant.

Canonical correlation analysis in the Barnett-Preisendorfer form first
reduces each field to a few EOFs, whitens them, and then finds the pairs of
maximum correlation. Keep `n_pre_pca` well below the sample size, or CCA finds
near-perfect correlations in noise. `predict` is the CCA regression forecast
of one field from the other.

```python
cca = xf.CanonicalCorrelationAnalysis(n_components=2, n_pre_pca=(6, 6))
cca.fit(left[:250], right[:250])
print("canonical correlations:", np.round(np.asarray(cca.canonical_correlations_), 2))
print("Bartlett p-values:     ", np.round(np.asarray(cca.bartlett_test()), 4))

forecast = np.asarray(cca.predict(left[250:]))      # (50, 30), right-field anomalies
print(forecast.shape)
```

Bartlett's test assumes independent samples by default; pass
`n_eff=` an effective sample size for red time series.
