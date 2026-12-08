<!-- xFieldDyn | Author: Jivesh Dixit -->

# xFieldDyn 0.4.0

Author: Jivesh Dixit

A machine-learning layer with methodological safeguards built in, and a second
test suite (`tests/test_ml_framework.py`, 34 tests; 70 in total).

## Neural engine (`identification/neural.py`)

- One Flax/Optax training loop shared by `NeuralInverseModel`,
  `WindowedNeuralInverseModel` and the new `NeuralRegressor`.
- Dropout (fresh `'dropout'` key every step, deterministic inference) and
  BatchNorm (running statistics kept in the train state). A `train`,
  `training` or `deterministic` argument on the module is detected and set.
- Validation (`validation_fraction`, `validation_split='tail'|'random'`,
  `validation_gap`, or explicit `validation_data`), early stopping
  (`patience`, `min_delta`) and restoration of the best epoch.
- `save(path)` / `load(path, X_example)`; `fit_series` with segment-aware
  rollout chains; the last partial batch is now used in every epoch.
- `NeuralRegressor`: any module as `X -> Y` with independent input and output
  shapes (downscaling, field-to-index, direct multi-lead forecasting).

## Forecasters (`identification/forecasters.py`)

- `RegressorAdapter`: any scikit-learn-style regressor (RF, XGBoost, LightGBM,
  CatBoost, ridge, SVR, k-NN) on N-D arrays; native multi-output where
  supported, one clone per output otherwise.
- `RecursiveForecaster` (feedback) and `DirectForecaster` (one model per lead),
  usable inside `LIMPipeline` (`requires_series`).
- Baselines: `PersistenceForecaster`, `ClimatologyForecaster`,
  `DampedPersistenceForecaster`.

## Splits, scaling and tests (`validation.py`, `preprocessing.py`)

- `KFoldSplit` (optional shuffle), `RandomSplit`, `GroupKFoldSplit`,
  `LeaveOneGroupOut`, `train_val_test_split(mode='sequential'|'random', gap=)`;
  every splitter takes `split(X, groups=None)` and declares whether it shuffles.
- Scalers gain `per='feature'|'channel'|'global'`, NaN-aware statistics and an
  exact inverse; new `RobustScaler`; `make_scaler(name, **kw)`.
- `diebold_mariano`: HLN-corrected, AR(1)-prewhitened Newey-West variance with
  Andrews bandwidth (simulated size 5.4-6.6% at nominal 5% across AR(0)-AR(0.9)
  errors; conservative for overlapping multi-step errors).

## Experiments (`experiment.py`)

- `cross_validate`: regression or forecast task; scalers and models refitted
  inside each fold; forecast training pairs built only from training times
  and test pairs only from test times; pooled skill with moving-block
  bootstrap CIs; seed repeats; warning for shuffling splitters on forecasts.
- `compare_models` / `ablation_study`: identical folds, paired block-bootstrap
  CI of the difference, Diebold-Mariano test, skill relative to a reference.
- `tune`: grid, random (`Uniform`, `LogUniform`, `IntUniform`, `Choice`) or
  Optuna TPE; scalers and feature sets can be tuned with model parameters.
- `nested_cross_validate`: honest performance of the tuned procedure.

## Behaviour changes

- `StandardScaler.inverse_transform` is now the exact inverse of `transform`.
- Neural training uses every sample in each epoch (previously the remainder
  after the last full batch was dropped), so retrained networks differ
  slightly from 0.3.0.

# xFieldDyn 0.3.0

Author: Jivesh Dixit

Review fixes for the linear methods, a set of new linear tools, and a regression
test suite (`tests/test_linear_methods.py`, 36 tests, each checked against an
independent reference or a system with a known answer).

## Fixes that change results

1. **Pipelines: time axis of preprocessing.** `LIMPipeline` / `DirectPipeline`
   used to run time-dependent preprocessors (`Detrender` linear/harmonic) on
   `vstack([X_t0, X_t1])` as if it were one series. Now every row carries its
   time step: use `fit_series(X, lag)` (recommended), `fit(..., lag=)` or
   `fit(..., t0_steps=, t1_steps=)`. `fit` raises if a time-dependent step is
   present and no time information is given.
2. **Pipelines: back-transform at the verification time.** `predict` adds the
   trend / seasonal cycle back at `time_steps + lead_time * lead_scale`, not at
   the initial time. `time_steps` may be a scalar (ensemble members sharing a date).
3. **Missing values.** `Detrender` fits each feature on its finite samples
   (masked least squares in float64) and keeps NaNs; `seasonal_anomaly` no
   longer zero-fills, and places samples by their dates. `filter_time` no
   longer zero-fills: FIR filters propagate gaps honestly, `fill_gaps=True`
   interpolates and restores, Butterworth always interpolates (with a warning).
4. **North's rule.** The last retained mode is compared with the first
   discarded eigenvalue. Pipelines pass `effective_dof`; the default is the
   number of pairs, not the number of stacked rows (error bars from a pipeline
   fit are therefore larger by about sqrt(2) than in 0.2.0).
5. **`CombinedEOF.normalized_pcs`** divides by the training-period PC standard
   deviations (`pc_std_`), as RMM requires.
6. **`MCA.permutation_test`** builds the null in the same (pre-PCA) space as
   the fit; optional moving-block permutation (`block_length`).
7. **`dispersion_curves`** returns each curve only on the side of k = 0 where
   the wave exists (no mirrored ER / MRG / EIG0 branches).
8. **`wheeler_kiladis` background** follows NCL `wkSpaceTime`: frequency-
   dependent 1-2-1 passes along wavenumber (|k| <= 27), 10 passes along
   frequency up to 0.8 cpd, positive frequencies only (negative half by
   symmetry); each segment is linearly detrended. `samples_per_day` places the
   schedule for sub-daily data. `split_symmetric` rejects asymmetric grids.
9. **`XarrayLIMPipeline`** selects the training grid points in `predict`
   (NaN raises, or `nan_policy='zero'`), drops points missing in either t0 or
   t1, and derives time steps from the time coordinate (`TimeAxis`: monthly,
   seasonal, yearly, daily/sub-daily, numeric, cftime).
10. **`ComplexEOF`** no longer tapers new data in `transform`. Default edge
    treatment is autoregressive extension (`edge='ar'`); `edge='taper'` keeps
    the old behaviour. Input precision is preserved.

## Smaller fixes

- `lanczos_weights` uses Duchon's n = (n_weights + 1)/2: all weights non-zero,
  identical to NCL `filwgts_lanczos`. (Affects `nlle.preprocess_index` only
  when `filter_kind='lanczos'` is chosen.)
- `LinearInverseModel(center=True)` removes the training mean and forecasts
  `mean_ + G (x - mean_)`.
- Deterministic signs: PCA / EEOF / CombinedEOF / REOF (largest loading
  positive), MCA and CCA pairs, ComplexEOF phase (largest loading real positive).
- `integrate_stochastic` returns x(dt) ... x(n dt), so the last entry is the
  final state.
- `red_noise_spectrum(sample_spacing=)`; `power_spectrum(return_dof=True)`
  with the exact Welch equivalent dof (`welch_dof`, Percival and Walden 1993).
- `anomaly_correlation_coefficient(axis=)` for spatial ACC per time or
  temporal ACC maps.
- `PCA` raises if `n_components` exceeds min(samples, features).

## New

- `regression_map`, `multiple_regression_map` (lagged, NaN-aware, Bretherton
  N_eff), `validation.fdr_significance` (Benjamini-Hochberg / Wilks 2016).
- `CanonicalCorrelationAnalysis` / `CCA` (Barnett-Preisendorfer, regression
  forecast, Bartlett test).
- `RotatedPCA` / `REOF`, `varimax`.
- `CyclostationaryLIM` / `CSLIM` (per-phase propagators, pooled windows,
  phase-dependent noise and error covariance).
- `make_lagged_pairs`; `fit_series` on `LinearInverseModel`, `CSLIM` and
  both pipelines (segments, gaps, ensemble members).
- `PCA.standardized_pcs`, `PCA.pattern_maps('regression' | 'correlation')`.
- `optimal_initial_condition` / `growth_curve` with initial and final norms.
- `HindcastClimatology` (lead- and start-month-dependent drift removal,
  leave-one-out option).
- `mean_squared_skill_score`, `tercile_thresholds`, `category_probabilities`,
  `observed_category`, `brier_score`, `brier_skill_score`,
  `ranked_probability_score`, `ranked_probability_skill_score`, `roc_curve`.
- `cross_spectrum` (coherence, phase, dof, significance threshold).
