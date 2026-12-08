# xFieldDyn
# Author: Jivesh Dixit
"""
xFieldDyn
=========

JAX-accelerated system identification, Linear Inverse Modeling and deep learning
for spatiotemporal fields.

Conventions used throughout
---------------------------
* Axis 0 is always the sample (time) axis; everything after it is feature
  structure. Preprocessing flattens and restores it automatically, so the same
  transformer works on ``(time, features)`` and ``(time, lat, lon, channels)``.
* Data flowing through the pipelines is row-major ``(samples, features)`` or
  ``(samples, spatial..., channels)``. Classical models transpose internally
  where their maths needs column vectors.
* Fitted attributes carry a trailing underscore (``components_``, ``history_``).

Quick start
-----------
::

    import xfielddyn as xf

    pipe = xf.LIMPipeline(xf.PCA(n_components=20), xf.LinearInverseModel(tau=1.0))
    model = xf.XarrayLIMPipeline(pipe).fit(da_t0, da_t1)
    forecast = model.predict(da_init, lead_times=[1, 2, 3])

The deep-learning layers live in the ``xfielddyn.nn`` subpackage::

    from xfielddyn.nn import CircularConv, make_loss
"""

import importlib

__version__ = "0.1.0"
__author__ = "Jivesh Dixit"

# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
from .pipeline import LIMPipeline, DirectPipeline, make_lagged_pairs

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
from .preprocessing import (
    Detrender,
    HindcastClimatology,
    AreaWeighter,
    cosine_latitude_weights,
    LaggedEmbedder,
    BaseScaler,
    StandardScaler,
    MinMaxScaler,
    PercentileScaler,
    RobustScaler,
    make_scaler,
)

# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
from .decomposition import (
    PCA,
    MaximumCovarianceAnalysis,
    MCA,
    EmpiricalOrthogonalTeleconnection,
    EOT,
    CombinedEOF,
    ExtendedEOF,
    EEOF,
    MSSA,
    ComplexEOF,
    CEOF,
    HilbertEOF,
    RotatedPCA,
    REOF,
    varimax,
    CanonicalCorrelationAnalysis,
    CCA,
)

# ---------------------------------------------------------------------------
# Identification (classical; the neural models load lazily, see __getattr__)
# ---------------------------------------------------------------------------
from .identification import (
    LinearInverseModel, POP, CyclostationaryLIM, CSLIM,
    RegressorAdapter, as_regressor, RecursiveForecaster, DirectForecaster,
    PersistenceForecaster, ClimatologyForecaster, DampedPersistenceForecaster,
)

# ---------------------------------------------------------------------------
# Filtering and spectral analysis
# ---------------------------------------------------------------------------
from .filters import (
    FIRFilter,
    LanczosFilter,
    GaussianFilter,
    RunningMeanFilter,
    ButterworthFilter,
    lanczos_weights,
    gaussian_weights,
    boxcar_weights,
)
from .spectral import (
    wheeler_kiladis,
    background_spectrum,
    dispersion_curves,
    split_symmetric,
    power_spectrum,
    red_noise_spectrum,
    welch_dof,
    cross_spectrum,
)

# ---------------------------------------------------------------------------
# Regression maps
# ---------------------------------------------------------------------------
from .regression import regression_map, multiple_regression_map

# ---------------------------------------------------------------------------
# Composed diagnostics
# ---------------------------------------------------------------------------
from .diagnostics import hovmoller, band_mean, seasonal_anomaly, filter_time

# ---------------------------------------------------------------------------
# NLLE predictability
# ---------------------------------------------------------------------------
from .nlle import (
    NLLEAnalysis,
    NLLEResult,
    detrend_month_wise,
    detrend_quadratic_grid,
    estimate_embedding_params,
    select_embedding,
    embed_time_series,
    vectorized_nlle_analysis,
    preprocess_index,
    eof_index,
    mme_aggregate,
    signal_to_noise_emergence,
    paired_wilcoxon,
    global_wavelet_spectrum,
)

# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
from .metrics import (
    anomaly_correlation_coefficient,
    root_mean_square_error,
    mean_absolute_error,
    skill_score,
    persistence_forecast,
    climatology_forecast,
    bivariate_correlation,
    bivariate_rmse,
    amplitude_phase_error,
    mjo_phase,
    mjo_amplitude,
    crps_ensemble,
    rank_histogram,
    spread_skill_ratio,
    mean_squared_skill_score,
    tercile_thresholds,
    category_probabilities,
    observed_category,
    brier_score,
    brier_skill_score,
    ranked_probability_score,
    ranked_probability_skill_score,
    roc_curve,
)
from .validation import (
    autocorrelation,
    decorrelation_time,
    effective_sample_size,
    effective_sample_size_bivariate,
    effective_dof_field,
    correlation_significance,
    fdr_significance,
    BlockTimeSeriesSplit,
    ExpandingWindowSplit,
    RollingWindowSplit,
    KFoldSplit,
    RandomSplit,
    GroupKFoldSplit,
    LeaveOneGroupOut,
    train_val_test_split,
    diebold_mariano,
    suggest_gap,
    moving_block_bootstrap,
    bootstrap_confidence_interval,
)

# ---------------------------------------------------------------------------
# Experiments: cross-validation, comparison, ablation, tuning
# ---------------------------------------------------------------------------
from .experiment import (
    cross_validate,
    compare_models,
    ablation_study,
    tune,
    nested_cross_validate,
    merge_config,
    Uniform,
    LogUniform,
    IntUniform,
    Choice,
)

# ---------------------------------------------------------------------------
# Xarray wrappers
# ---------------------------------------------------------------------------
from .wrappers import XarrayLIMPipeline, FieldStacker, XarrayMultiField, TimeAxis

# ---------------------------------------------------------------------------
# Base classes (for users writing their own estimators)
# ---------------------------------------------------------------------------
from .base import (
    BaseEstimator,
    BaseDecomposition,
    BaseCrossDecomposition,
    BaseIdentification,
    BaseFilter,
)


# ---------------------------------------------------------------------------
# Lazy attributes (PEP 562)
#
# The neural models pull in Flax and Optax. Loading them on demand keeps
# `import xfielddyn` cheap for classical work, and turns a missing optional
# dependency into an actionable message rather than a traceback from deep inside
# the import machinery.
# ---------------------------------------------------------------------------

_LAZY_ATTRS = {
    "NeuralInverseModel": "xfielddyn.identification.neural",
    "WindowedNeuralInverseModel": "xfielddyn.identification.neural",
    "NeuralRegressor": "xfielddyn.identification.neural",
}

_SUBMODULES = {
    "base", "filters", "metrics", "pipeline", "preprocessing", "spectral",
    "validation", "decomposition", "diagnostics", "identification", "nlle",
    "nn", "wrappers", "regression", "experiment",
}

_DL_HINT = (
    "{name} requires Flax and Optax, which are not installed. Run:\n"
    "    pip install flax optax\n"
    "The classical side of xFieldDyn (LIM, CS-LIM, PCA, REOF, MCA, CCA, EOT, "
    "EEOF, CEOF, regression, filters, spectra, metrics, validation) does not need them."
)


def __getattr__(name):
    if name in _LAZY_ATTRS:
        try:
            module = importlib.import_module(_LAZY_ATTRS[name])
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(_DL_HINT.format(name=name)) from exc
        value = getattr(module, name)
        globals()[name] = value
        return value

    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | _SUBMODULES | set(globals()))


__all__ = [
    "__version__",
    # pipelines
    "LIMPipeline", "DirectPipeline", "make_lagged_pairs",
    # preprocessing
    "Detrender", "HindcastClimatology", "AreaWeighter", "cosine_latitude_weights", "LaggedEmbedder",
    "BaseScaler", "StandardScaler", "MinMaxScaler", "PercentileScaler", "RobustScaler",
    "make_scaler",
    # decomposition
    "PCA", "MaximumCovarianceAnalysis", "MCA",
    "EmpiricalOrthogonalTeleconnection", "EOT", "CombinedEOF",
    "ExtendedEOF", "EEOF", "MSSA", "ComplexEOF", "CEOF", "HilbertEOF",
    "RotatedPCA", "REOF", "varimax", "CanonicalCorrelationAnalysis", "CCA",
    # identification
    "LinearInverseModel", "POP", "CyclostationaryLIM", "CSLIM",
    "RegressorAdapter", "as_regressor", "RecursiveForecaster", "DirectForecaster",
    "PersistenceForecaster", "ClimatologyForecaster", "DampedPersistenceForecaster",
    "NeuralInverseModel", "WindowedNeuralInverseModel", "NeuralRegressor",  # lazy
    # filters
    "FIRFilter", "LanczosFilter", "GaussianFilter", "RunningMeanFilter",
    "ButterworthFilter", "lanczos_weights", "gaussian_weights", "boxcar_weights",
    # spectral
    "wheeler_kiladis", "background_spectrum", "dispersion_curves",
    "split_symmetric", "power_spectrum", "red_noise_spectrum", "welch_dof",
    "cross_spectrum",
    # regression
    "regression_map", "multiple_regression_map",
    # diagnostics
    "hovmoller", "band_mean", "seasonal_anomaly", "filter_time",
    # nlle
    "NLLEAnalysis", "NLLEResult", "detrend_month_wise", "detrend_quadratic_grid",
    "estimate_embedding_params", "select_embedding", "embed_time_series",
    "vectorized_nlle_analysis", "preprocess_index", "eof_index",
    "mme_aggregate", "signal_to_noise_emergence", "paired_wilcoxon",
    "global_wavelet_spectrum",
    # metrics
    "anomaly_correlation_coefficient", "root_mean_square_error",
    "mean_absolute_error", "skill_score", "persistence_forecast",
    "climatology_forecast", "bivariate_correlation", "bivariate_rmse",
    "amplitude_phase_error", "mjo_phase", "mjo_amplitude", "crps_ensemble",
    "rank_histogram", "spread_skill_ratio", "mean_squared_skill_score",
    "tercile_thresholds", "category_probabilities", "observed_category",
    "brier_score", "brier_skill_score", "ranked_probability_score",
    "ranked_probability_skill_score", "roc_curve",
    # validation
    "autocorrelation", "decorrelation_time", "effective_sample_size",
    "effective_sample_size_bivariate", "effective_dof_field",
    "correlation_significance", "fdr_significance", "BlockTimeSeriesSplit",
    "ExpandingWindowSplit",
    "RollingWindowSplit", "suggest_gap", "moving_block_bootstrap",
    "bootstrap_confidence_interval", "KFoldSplit", "RandomSplit", "GroupKFoldSplit",
    "LeaveOneGroupOut", "train_val_test_split", "diebold_mariano",
    # experiments
    "cross_validate", "compare_models", "ablation_study", "tune",
    "nested_cross_validate", "merge_config", "Uniform", "LogUniform", "IntUniform",
    "Choice",
    # wrappers
    "XarrayLIMPipeline", "FieldStacker", "XarrayMultiField", "TimeAxis",
    # base classes
    "BaseEstimator", "BaseDecomposition", "BaseCrossDecomposition",
    "BaseIdentification", "BaseFilter",
]
