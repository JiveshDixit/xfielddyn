<!-- xFieldDyn | Author: Jivesh Dixit -->

# xFieldDyn

Linear inverse models, field decompositions and machine learning for climate and
fluid fields, built on JAX and xarray.

Author: Jivesh Dixit

xFieldDyn brings the classical empirical-dynamics toolkit (EOFs, LIM, POPs,
optimal growth) and modern learners (Flax networks, tree ensembles) under one
interface, with the evaluation machinery needed to compare them honestly on
autocorrelated geophysical data.

## Installation

```bash
conda install -c conda-forge xfielddyn          # once the conda-forge package is live (Linux, macOS)
pip install "xfielddyn @ git+https://github.com/JiveshDixit/xfielddyn@v0.1.0"
```

The core needs NumPy, SciPy, JAX, xarray and pandas. The neural models, tree
ensembles, Optuna tuning and the wavelet helper load their libraries only when
used.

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

## Testing

```bash
git clone https://github.com/JiveshDixit/xfielddyn && cd xfielddyn && pip install -e ".[test,nn,ml]"
pytest
```

Every test compares against an independent reference (SciPy, scikit-learn, a
published algorithm) or a synthetic system with a known answer.

## Platforms

Linux and macOS. JAX on native Windows is experimental and conda-forge does not
build `jaxlib` for Windows; use WSL2 there.

## License

MIT. See `LICENSE`.
