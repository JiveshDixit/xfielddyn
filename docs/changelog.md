<!-- xFieldDyn | Author: Jivesh Dixit -->

# Changelog

## 0.1.0 (2026-12-08)

First public release, on PyPI and GitHub.

Preprocessing
: NaN-aware harmonic, linear and mean detrending with explicit time steps;
  area weighting; standard, min-max, percentile and robust scalers with
  per-feature, per-channel or global statistics; lead- and start-month-dependent
  hindcast climatology with leave-one-out cross-validation; lagged embedding.

Decompositions
: PCA/EOF with North's rule (including the first discarded eigenvalue),
  standardized PCs and regression or correlation pattern maps; varimax-rotated
  EOFs; combined EOFs; extended EOFs and MSSA; complex EOFs with
  autoregressive edge extension; EOTs; MCA with a permutation test in the
  space of the fit (optionally block-permuted); Barnett-Preisendorfer CCA with
  regression forecasts and Bartlett's test.

Dynamical models
: Linear inverse model with eigenmodes, optimal growth under arbitrary norm
  kernels, growth curves, forecast error covariance, theoretical skill, the
  tau test and stochastic integration; cyclostationary LIM.

Machine learning
: `RegressorAdapter` for any scikit-learn-style regressor on N-D arrays;
  recursive and direct forecasters; persistence, climatology and damped
  persistence baselines; neural inverse models for any Flax module, with
  dropout, batch normalisation, multi-step rollout training, validation,
  early stopping, and save/load; windowed sequence models; `NeuralRegressor`;
  circular convolutions, ConvLSTM, U-Net and latitude-weighted losses in
  `xfielddyn.nn`.

Evaluation
: Blocked, expanding, rolling, k-fold, random and group splitters;
  train/validation/test splits with gaps; leak-free cross-validation for
  regression and forecasting; model comparison with paired block-bootstrap
  intervals and a prewhitened Diebold-Mariano test; ablation studies; grid,
  random and Optuna tuning; nested cross-validation; deterministic,
  MJO-specific and probabilistic verification scores.

Diagnostics
: Lanczos, Gaussian, running-mean and Butterworth filters;
  Wheeler-Kiladis spectra with the NCL background smoothing and Matsuno
  dispersion curves; Welch power and cross spectra with red-noise tests;
  regression maps with Bretherton effective sample sizes and FDR field
  significance; Hovmoller diagrams; NLLE predictability.

xarray
: `XarrayLIMPipeline` with ensembles, missing values, time bookkeeping and a
  spatial (unflattened) mode for convolutional networks; `FieldStacker`;
  `XarrayMultiField`.
