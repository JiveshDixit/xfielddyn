<!-- xFieldDyn | Author: Jivesh Dixit -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/JiveshDixit/xfielddyn/main/docs/_static/logo-full-dark.png">
    <img src="https://raw.githubusercontent.com/JiveshDixit/xfielddyn/main/docs/_static/logo-full-light.png" alt="xFieldDyn: field dynamics for Python" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/xfielddyn/"><img src="https://img.shields.io/pypi/v/xfielddyn?color=0e7490" alt="PyPI version"></a>
  <a href="https://pypi.org/project/xfielddyn/"><img src="https://img.shields.io/pypi/pyversions/xfielddyn" alt="Python versions"></a>
  <a href="https://pepy.tech/projects/xfielddyn"><img src="https://static.pepy.tech/badge/xfielddyn" alt="Total downloads"></a>
  <a href="https://pepy.tech/projects/xfielddyn"><img src="https://static.pepy.tech/badge/xfielddyn/month" alt="Monthly downloads"></a>
  <a href="https://xfielddyn.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/xfielddyn/badge/?version=latest" alt="Documentation status"></a>
  <a href="https://github.com/JiveshDixit/xfielddyn/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-c2410c" alt="MIT license"></a>
  <!-- Add when the conda-forge package is live:
  <a href="https://anaconda.org/conda-forge/xfielddyn"><img src="https://img.shields.io/conda/vn/conda-forge/xfielddyn" alt="conda-forge version"></a>
  -->
</p>

<p align="center">
  <a href="https://xfielddyn.readthedocs.io">Documentation</a> ·
  <a href="https://xfielddyn.readthedocs.io/en/latest/quickstart.html">Getting started</a> ·
  <a href="https://xfielddyn.readthedocs.io/en/latest/api/index.html">API reference</a> ·
  <a href="https://github.com/JiveshDixit/xfielddyn/blob/main/CHANGES.md">Changelog</a> ·
  <a href="#citing">Citing</a>
</p>

Linear inverse models, field decompositions and machine learning for climate and
fluid fields, built on JAX and xarray.

Author: Jivesh Dixit

xFieldDyn brings the classical empirical-dynamics toolkit (EOFs, LIM, POPs,
optimal growth) and modern learners (Flax networks, tree ensembles) under one
interface, with the evaluation machinery needed to compare them honestly on
autocorrelated geophysical data. The same code runs on a laptop CPU or a GPU
node, and labelled fields go in and come out as xarray objects.

## Installation

```bash
pip install xfielddyn
```

The core needs NumPy, SciPy, JAX, xarray and pandas. Optional parts load their
libraries only when used, and can be installed as extras:

| Extra | Adds | Needed for |
|---|---|---|
| `nn` | Flax, Optax | neural inverse models, U-Net and ConvLSTM layers |
| `ml` | scikit-learn, Optuna | scikit-learn regressors, Optuna tuning |
| `boost` | XGBoost, LightGBM | gradient-boosted forecasters |
| `wavelet` | pycwt | wavelet spectra |
| `all` | everything above except pycwt | |

```bash
pip install "xfielddyn[nn,ml]"
```

For a GPU, install the JAX build for your CUDA version as described in the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html);
xFieldDyn then uses it without further changes. A conda-forge package
(`conda install -c conda-forge xfielddyn`) is under review.

## What is in it

Preprocessing: harmonic seasonal-cycle and trend removal with NaN-aware fits,
area weighting, scalers (standard, min-max, percentile, robust; per grid point,
per channel or global), lead-dependent hindcast climatology, lagged embedding.

Decompositions: PCA/EOF with North's rule and regression/correlation patterns,
varimax-rotated EOFs, combined (multivariate, RMM-style) EOFs, extended EOFs /
MSSA, complex (Hilbert) EOFs, empirical orthogonal teleconnections, MCA and
Barnett-Preisendorfer CCA.

Dynamics: Linear Inverse Model (eigenmodes/POPs, optimal growth with norm
kernels, forecast error covariance, tau test, stochastic integration),
cyclostationary LIM, neural inverse models (any Flax module, including Dropout
and BatchNorm), recursive and direct forecasters around any scikit-learn-style
regressor, and persistence, climatology and damped-persistence baselines.

Diagnostics: regression and correlation maps with effective sample size and FDR
field significance, Lanczos / Gaussian / Butterworth filters, Wheeler-Kiladis
spectra with Matsuno curves, Welch and cross spectra, Hovmoller diagrams, NLLE
predictability.

Evaluation: deterministic and probabilistic scores (ACC, MSSS, bivariate MJO
skill, CRPS, Brier, RPSS, ROC), blocked, grouped and random cross-validation,
paired model comparison (block bootstrap, Diebold-Mariano), ablation studies,
grid / random / Optuna tuning and nested cross-validation.

## Architecture

```mermaid
flowchart LR
    IN["Input field<br/>xarray.DataArray<br/>(time, lat, lon)"]
    PRE["Preprocessing<br/>preprocessing.py<br/>Detrender, scalers,<br/>AreaWeighter, LaggedEmbedder"]
    DEC["Decomposition<br/>decomposition/<br/>PCA/EOF, rotated, combined,<br/>extended, complex EOFs,<br/>EOT, MCA, CCA"]
    IDN["Identification<br/>identification/<br/>LIM, cyclostationary LIM,<br/>NeuralInverseModel,<br/>Recursive/Direct forecasters,<br/>baselines"]
    OUT["Forecast<br/>xarray.DataArray<br/>(lead_time, lat, lon)"]
    NN["nn/<br/>ConvLSTM, U-Net,<br/>latitude-weighted losses"]
    EV["Evaluation<br/>validation.py, experiment.py, metrics.py<br/>leak-free splits, compare_models,<br/>bootstrap, Diebold-Mariano"]
    DG["Diagnostics<br/>regression.py, spectral.py,<br/>filters.py, nlle.py"]

    IN --> PRE --> DEC --> IDN --> OUT
    PRE -. "DirectPipeline<br/>(no decomposition)" .-> IDN
    NN --> IDN
    IDN --> EV
    IN --> DG

    classDef io fill:#f1f5f9,stroke:#334155,color:#1e293b
    classDef pre fill:#ecfeff,stroke:#0891b2,color:#164e63
    classDef dec fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef idn fill:#fff7ed,stroke:#ea580c,color:#7c2d12
    classDef side fill:#fdf2f8,stroke:#db2777,color:#831843
    class IN,OUT io
    class PRE pre
    class DEC dec
    class IDN,NN idn
    class EV,DG side
```

All stages sit on `base.py` (one `fit` / `transform` / `predict` interface) and
run on JAX, NumPy, SciPy and xarray. `wrappers/` (`XarrayLIMPipeline`,
`FieldStacker`, `XarrayMultiField`) carries coordinates, ensemble members and
attributes from the input field through to the forecast.

A forecast passes through up to three stages, each a separate estimator with
`fit`, `transform` and `predict` methods. Preprocessing removes the seasonal
cycle and trend and scales the data; a decomposition reduces the field to a few
principal components; an identification model learns how the state evolves and
forecasts it. `LIMPipeline` chains all three, `DirectPipeline` skips the
decomposition so that spatial networks see the full field, and
`XarrayLIMPipeline` wraps either one so that coordinates, ensemble members and
attributes survive the round trip.

The package follows a few rules throughout:

- Arrays have samples (usually time) on the first axis: `(time, features)` for
  indices and principal components, `(time, lat, lon, channels)` for fields.
  Preprocessing works on fields of any dimension.
- Every forecasting model, classical or machine learning, has the same
  `fit(X_t0, X_t1)`, `fit_series(X, lag)` and `predict(X_init, lead_time)` methods, which
  is what lets the evaluation functions treat them alike.
- Neural models are bring-your-own-architecture: `NeuralInverseModel` trains any
  `flax.linen.Module` whose output has the shape of its input, and forecasts by
  feeding its output back in.
- Numerical kernels are JIT-compiled with JAX. Arguments that set array shapes
  or loop lengths are static, so compiled functions are reused across calls.
- Anything that learns from data is refitted inside each training fold, and
  forecast pairs never cross a test boundary, so cross-validated skill is free
  of leakage.

## Quick start

```python
import xfielddyn as xf

# EOF-truncated LIM on monthly anomalies, seasonal cycle removed inside the pipeline
pipe = xf.LIMPipeline(
    xf.PCA(n_components=15),
    xf.LinearInverseModel(tau=1.0),
    preprocessors=[xf.Detrender("harmonic", period=12)],
)
model = xf.XarrayLIMPipeline(pipe).fit(sst.isel(time=slice(None, -1)),
                                       sst.isel(time=slice(1, None)))
forecast = model.predict(sst.isel(time=-1), lead_times=[1, 3, 6])
```

Comparing models on identical, leak-free folds:

```python
from xgboost import XGBRegressor

table = xf.compare_models(
    {
        "persistence": {"model": xf.PersistenceForecaster},
        "LIM": {"model": lambda **p: xf.LIMPipeline(xf.PCA(15), xf.LinearInverseModel())},
        "XGBoost": {"model": lambda **p: xf.LIMPipeline(
            xf.PCA(15), xf.DirectForecaster(XGBRegressor(**p), leads=[1, 3, 6]))},
    },
    X, task="forecast", leads=[1, 3, 6],
    splitter=xf.BlockTimeSeriesSplit(5, gap=xf.suggest_gap(X)),
    reference="persistence",
).table
```

The [user guide](https://xfielddyn.readthedocs.io/en/latest/user_guide/index.html)
covers each stage in detail, including spatial networks, MJO indices and
regression maps.

## Testing

```bash
git clone https://github.com/JiveshDixit/xfielddyn && cd xfielddyn && pip install -e ".[test,nn,ml]"
pytest
```

Every test compares against an independent reference (SciPy, scikit-learn, a
published algorithm) or a synthetic system with a known answer.

## Platforms

Python 3.11 or later on Linux and macOS. JAX on native Windows is experimental
and conda-forge does not build `jaxlib` for Windows; use WSL2 there.

## Citing

If xFieldDyn contributes to published work, please cite the software and the
version you used:

> Dixit, J. (2026). xFieldDyn: linear inverse models, field decompositions and
> machine learning for climate and fluid fields (version 0.1.0).
> https://github.com/JiveshDixit/xfielddyn

```bibtex
@software{dixit_xfielddyn,
  author  = {Dixit, Jivesh},
  title   = {{xFieldDyn}: linear inverse models, field decompositions and
             machine learning for climate and fluid fields},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/JiveshDixit/xfielddyn}
}
```

Please also cite the papers behind the methods you use; the
[citing page](https://xfielddyn.readthedocs.io/en/latest/citing.html) lists them.

## Contributing

Bug reports, questions and suggestions are welcome as
[GitHub issues](https://github.com/JiveshDixit/xfielddyn/issues). Pull requests
should include a test against an independent reference.

## License

MIT. See [`LICENSE`](https://github.com/JiveshDixit/xfielddyn/blob/main/LICENSE).
