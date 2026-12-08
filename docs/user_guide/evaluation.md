<!-- xFieldDyn | Author: Jivesh Dixit -->

# Evaluation

Geophysical records are short and autocorrelated, which makes it easy to
overstate skill. Neighbouring samples carry almost the same information, so a
random train/test split lets the model see its test cases; a scaler or EOF
basis fitted on the whole record leaks the test period into training; a
tuned model scored on the folds used to tune it looks better than it is.

The {mod}`experiment <xfielddyn.experiment>` functions are built to avoid
these mistakes by default:

- scalers and models are refitted inside every fold, on training data only;
- in forecast mode, training pairs are formed only from training times and
  test pairs only from test times, so no pair straddles a split;
- every model in a comparison or ablation sees identical folds;
- skill is pooled over all out-of-fold predictions, with moving-block
  bootstrap confidence intervals whose block length comes from the data's
  decorrelation time;
- comparisons are paired: a bootstrap interval of the metric difference on the
  same resampled times, and a prewhitened Diebold-Mariano test;
- nested cross-validation gives the honest skill of a tuned model;
- a warning is raised when a shuffling splitter is used for forecasting.

This page needs scikit-learn and LightGBM (`pip install "xfielddyn[ml,boost]"`).

## Splitting data

```python
import numpy as np
import xfielddyn as xf

X = np.zeros((120, 1))
```

**Sequential data.** {class}`~xfielddyn.BlockTimeSeriesSplit` tests on
contiguous blocks and purges `gap` samples on each side of the test block
from training. {class}`~xfielddyn.ExpandingWindowSplit` and
{class}`~xfielddyn.RollingWindowSplit` only ever train on the past, for
operational-style hindcasts.

```python
for train_idx, test_idx in xf.BlockTimeSeriesSplit(n_splits=4, gap=6).split(X):
    print(f"test {test_idx.min():3d}-{test_idx.max():3d}   train size {train_idx.size}")

for train_idx, test_idx in xf.ExpandingWindowSplit(n_splits=3, gap=6).split(X):
    print(f"train 0-{train_idx.max():3d}   test {test_idx.min():3d}-{test_idx.max():3d}")
```

{func}`~xfielddyn.suggest_gap` recommends a gap of twice the median
decorrelation time of the data.

**Exchangeable samples.** When samples really are independent (separate
ensemble members, different storms, rows of a downscaling problem with no
time order), {class}`~xfielddyn.KFoldSplit` (shuffled by default) and
{class}`~xfielddyn.RandomSplit` are appropriate.

**Groups.** {class}`~xfielddyn.GroupKFoldSplit` and
{class}`~xfielddyn.LeaveOneGroupOut` keep every sample of a group in the same
fold: leave-one-year-out for monthly data, or leave-one-member-out for an
ensemble.

```python
years = np.repeat(np.arange(2001, 2011), 12)
for train_idx, test_idx in list(xf.LeaveOneGroupOut().split(X, groups=years))[:2]:
    print("held-out year:", np.unique(years[test_idx]))
```

For a single split there is {func}`~xfielddyn.train_val_test_split`, with
`mode="sequential"` (and a `gap`) or `mode="random"`:

```python
tr, va, te = xf.train_val_test_split(120, val_size=0.15, test_size=0.15, mode="sequential", gap=6)
print(tr.max(), va.min(), va.max(), te.min())
```

## Describing a model

The experiment functions take a model as a plain dictionary, so the same
description can be cross-validated, compared, ablated and tuned:

```python
from sklearn.linear_model import Ridge

config = {
    "model": Ridge,               # a factory: called as model(**params) in every fold
    "params": {"alpha": 1.0},
    "scaler_x": "standard",       # name, ("name", {options}), an instance, or None
    "scaler_y": None,             # regression task only
    "features": None,             # keep these indices of the last input axis
    "drop_features": None,        # or drop these
}
```

A class is a factory, and so is a lambda, which is how pipelines are
described: `{"model": lambda **p: xf.LIMPipeline(xf.PCA(10), xf.LinearInverseModel())}`.
If the factory hides the model's seed argument, name it in `"seed_param"` so
that seed repeats (`n_repeats`) can vary it.

## Regression problems

The regression task maps predictors X to a target Y, one row per case. The
target here depends on two predictors linearly and on an interaction of two
others; the last four predictors are noise.

```python
rng = np.random.default_rng(4)
years = np.repeat(np.arange(1981, 2021), 12)
n = years.size
X = rng.standard_normal((n, 9))
y = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 1.5 * X[:, 3] * X[:, 4] + 0.6 * rng.standard_normal(n)

splitter = xf.GroupKFoldSplit(n_splits=5)          # whole years stay together

result = xf.cross_validate(config, X, y, splitter=splitter, groups=years)
print(result.pooled.round(3).to_string(index=False))
```

`result.pooled` holds the skill of all out-of-fold predictions pooled
together, with a bootstrap confidence interval; `result.fold_scores` has one
row per fold; `result.predictions` keeps the out-of-fold predictions
themselves.

## Comparing models

{func}`~xfielddyn.compare_models` cross-validates several configurations on
identical folds and compares each with a reference:

```python
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor

comparison = xf.compare_models(
    {
        "ridge": config,
        "random forest": {"model": RandomForestRegressor,
                          "params": {"n_estimators": 200, "min_samples_leaf": 5},
                          "seed_param": "random_state"},
        "LightGBM": {"model": LGBMRegressor,
                     "params": {"n_estimators": 300, "learning_rate": 0.05, "verbose": -1}},
    },
    X, y, splitter=splitter, groups=years, metric="rmse", reference="ridge",
)
cols = ["model", "value", "ci_low", "ci_high", "diff_ci_low", "diff_ci_high", "skill_vs_ref", "dm_p"]
print(comparison.table[cols].round(3).to_string(index=False))
```

`diff_ci_low` and `diff_ci_high` bound the difference in RMSE from the
reference, from a paired block bootstrap. An interval that excludes zero, with
a small Diebold-Mariano p-value `dm_p`, means the difference is unlikely to be
sampling noise. Here LightGBM captures the interaction between the third and
fourth predictors, which ridge regression cannot represent, and beats it
clearly. The random forest, with these settings, does slightly worse than
ridge, and the comparison says so with an interval rather than leaving it to
impression.

## Forecast problems

In forecast mode X is one record `(time, ...)` and the target is the record
itself `leads` steps ahead. Put every step that learns from data inside the
model, including the EOF basis, so that it is refitted on training times only:

```python
A = np.array([[0.8, 0.3, 0.0], [-0.3, 0.8, 0.0], [0.0, 0.0, 0.6]])
Z = np.zeros((1500, 3))
for t in range(1, 1500):
    Z[t] = A @ Z[t - 1] + 0.5 * rng.standard_normal(3)
field = Z @ rng.standard_normal((3, 40)) + 0.3 * rng.standard_normal((1500, 40))

forecast_cmp = xf.compare_models(
    {
        "persistence": {"model": xf.PersistenceForecaster},
        "LIM": {"model": lambda **p: xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel())},
        "random forest": {
            "model": lambda **p: xf.LIMPipeline(
                xf.PCA(3), xf.DirectForecaster(RandomForestRegressor(**p), leads=[1, 3, 6])),
            "params": {"n_estimators": 100, "min_samples_leaf": 5},
            "seed_param": "random_state",
        },
    },
    field,
    task="forecast",
    leads=[1, 3, 6],
    splitter=xf.BlockTimeSeriesSplit(5, gap=xf.suggest_gap(field)),
    metric="rmse",
    reference="persistence",
    n_boot=300,
)
print(forecast_cmp.table[["model", "lead", "value", "ci_low", "ci_high",
                          "skill_vs_ref", "dm_p"]].round(3).to_string(index=False))
```

Leads are counted in samples. Models are fitted with `fit(X_t0, X_t1)`, or
with `fit_series` when they need the whole series (such as a
`DirectForecaster`), and forecast with `predict(X, lead)`.

## Ablation studies

An ablation compares the full configuration with variants that remove or
change one part. Feature groups are removed with `drop_features` (or kept with
`features`); any other entry of the configuration, such as the scaler or a
parameter, can be changed the same way.

```python
ablation = xf.ablation_study(
    config,
    {
        "without x0": {"drop_features": [0]},
        "without x3, x4": {"drop_features": [3, 4]},
        "noise predictors only": {"features": [5, 6, 7, 8]},
        "no scaling": {"scaler_x": None},
    },
    X, y, splitter=splitter, groups=years,
)
print(ablation.table[["model", "value", "diff_ci_low", "diff_ci_high", "dm_p"]].round(3).to_string(index=False))
```

Removing the first predictor costs a lot. Removing the third and fourth costs
nothing, because ridge regression could not use their interaction in the
first place: an ablation measures what a particular model takes from a
feature, not what the feature contains. Run it with the model you intend to
use.

## Hyper-parameter tuning

{func}`~xfielddyn.tune` searches by cross-validation with `method="grid"`,
`"random"` or `"optuna"`. A search space is a dictionary of lists or
distributions ({class}`~xfielddyn.Uniform`, {class}`~xfielddyn.LogUniform`,
{class}`~xfielddyn.IntUniform`, {class}`~xfielddyn.Choice`). Configuration
entries such as `scaler_x` can be searched too.

```python
grid = xf.tune(
    {"model": LGBMRegressor, "params": {"verbose": -1}},
    {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "num_leaves": [7, 31]},
    X, y, method="grid", splitter=splitter, groups=years,
)
print(grid.best_params, round(grid.best_score, 3))

random_search = xf.tune(
    {"model": LGBMRegressor, "params": {"verbose": -1}},
    {
        "n_estimators": xf.IntUniform(50, 400),
        "learning_rate": xf.LogUniform(0.01, 0.3),
        "num_leaves": xf.Choice([7, 15, 31]),
        "scaler_x": ["standard", None],
    },
    X, y, method="random", n_iter=12, splitter=splitter, groups=years,
)
print(random_search.best_params)
print(random_search.table.head(3).round(3).to_string(index=False))
```

`best_config` is the input configuration with the best choices merged in,
ready to pass to {func}`~xfielddyn.cross_validate` or
{func}`~xfielddyn.compare_models`. With Optuna installed, `method="optuna"`
uses its TPE sampler with the same space.

## Nested cross-validation

The best score found by tuning is optimistic, because the folds that chose
the parameters also scored them. {func}`~xfielddyn.nested_cross_validate`
tunes inside each outer training set and evaluates on the outer test fold, so
the outer score is an honest estimate of the whole procedure.

```python
nested = xf.nested_cross_validate(
    config,
    {"alpha": xf.LogUniform(1e-3, 1e3)},
    X, y,
    outer_splitter=xf.GroupKFoldSplit(5),
    inner_splitter=xf.GroupKFoldSplit(4),
    groups=years,
    method="random",
    n_iter=10,
)
print(nested.outer.pooled.round(3).to_string(index=False))
print("chosen alpha per outer fold:", [round(p["alpha"], 3) for p in nested.best_params])
```

## Significance tests on their own

The tests used inside the comparisons are also available directly.
{func}`~xfielddyn.diebold_mariano` compares two sets of forecast errors on the
same verification times:

```python
errors_a = rng.standard_normal(300)
errors_b = 1.2 * rng.standard_normal(300)
print(xf.diebold_mariano(errors_a, errors_b, horizon=1))
```

A negative statistic means the first method is more accurate. The variance of
the loss differential is estimated with a Newey-West kernel after AR(1)
prewhitening, which keeps the test close to its nominal size for persistent
errors.

{func}`~xfielddyn.bootstrap_confidence_interval` gives a moving-block bootstrap
interval for any statistic:

```python
series = np.cumsum(rng.standard_normal(400)) * 0.1 + rng.standard_normal(400)
low, high = xf.bootstrap_confidence_interval(np.mean, series, block_length=20)
print(round(low, 3), round(high, 3))
```

Field significance of maps is covered under
[Diagnostics](diagnostics.md#regression-maps-and-field-significance).
