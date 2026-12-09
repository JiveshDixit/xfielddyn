<!-- xFieldDyn | Author: Jivesh Dixit -->

# xFieldDyn

:::{div} xfd-hero
<img src="_static/logo-full-light.png" class="xfd-logo only-light" alt="xFieldDyn: field dynamics for Python">
<img src="_static/logo-full-dark.png" class="xfd-logo only-dark" alt="xFieldDyn: field dynamics for Python">
<p class="xfd-tagline">
Linear inverse models, field decompositions and machine learning for climate and
fluid fields, built on JAX and xarray.
</p>
:::

xFieldDyn puts the classical empirical-dynamics toolkit (EOFs, linear inverse
models, principal oscillation patterns, optimal growth) and modern learners
(Flax networks, random forests, gradient boosting) behind one interface. It also
provides the evaluation machinery needed to compare them fairly on
autocorrelated geophysical data: leak-free cross-validation, block-bootstrap
confidence intervals, paired significance tests, ablation and tuning.

```bash
pip install xfielddyn
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: quickstart
:link-type: doc

Install the package and fit, forecast and verify a LIM on a labelled field in a
few lines.
:::

:::{grid-item-card} User guide
:link: user_guide/index
:link-type: doc

Preprocessing, decompositions, linear inverse models, machine-learning
forecasters and how to evaluate them.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Every public class and function, with parameters, returns and the method
behind it.
:::

:::{grid-item-card} Changelog and citing
:link: changelog
:link-type: doc

What changed in each release, and how to cite xFieldDyn in a paper.
:::
::::

## What is in it

Preprocessing
: Harmonic seasonal-cycle and trend removal with NaN-aware fits, area
  weighting, scalers (standard, min-max, percentile, robust; per grid point,
  per channel or global), lead-dependent hindcast climatology and lagged
  embedding.

Decompositions
: PCA/EOF with North's rule and regression or correlation patterns,
  varimax-rotated EOFs, combined (multivariate) EOFs, extended EOFs and MSSA,
  complex (Hilbert) EOFs, empirical orthogonal teleconnections, maximum
  covariance analysis and Barnett-Preisendorfer CCA.

Dynamics
: Linear inverse model (eigenmodes, optimal growth with norm kernels, forecast
  error covariance, tau test, stochastic integration), cyclostationary LIM,
  neural inverse models around any Flax module, recursive and direct
  forecasters around any scikit-learn-style regressor, and persistence,
  climatology and damped-persistence baselines.

Diagnostics
: Regression and correlation maps with effective sample size and FDR field
  significance, Lanczos, Gaussian and Butterworth filters, Wheeler-Kiladis
  spectra with Matsuno curves, Welch and cross spectra, Hovmoller diagrams and
  NLLE predictability.

Evaluation
: ACC, MSSS, bivariate MJO skill, CRPS, Brier, RPSS and ROC; blocked, grouped
  and random cross-validation; paired model comparison with block bootstrap and
  Diebold-Mariano tests; ablation studies; grid, random and Optuna tuning; and
  nested cross-validation.

```{toctree}
:hidden:
:maxdepth: 2

installation
quickstart
user_guide/index
api/index
changelog
citing
```
