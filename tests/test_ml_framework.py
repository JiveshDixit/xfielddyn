# xFieldDyn
# Author: Jivesh Dixit
"""
Tests for the 0.4.0 machine-learning layer: neural engine, tabular and
baseline forecasters, splitters, scalers, Diebold-Mariano and the experiment
module (cross-validation, comparison, ablation, tuning, nested CV).

Optional dependencies (scikit-learn, XGBoost, LightGBM, Optuna, Flax) are
skipped when absent. Run with:  pytest -q tests/test_ml_framework.py
"""

import os
import tempfile
import warnings

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import xfielddyn as xf                     # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
sk = pytest.importorskip("sklearn")
from sklearn.linear_model import LinearRegression, Ridge          # noqa: E402
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  # noqa: E402


def rng(s):
    return np.random.default_rng(s)


@pytest.fixture(scope="module")
def var_process():
    A = np.array([[0.8, 0.3, 0.0], [-0.3, 0.8, 0.0], [0.0, 0.0, 0.6]])
    r = rng(0)
    Z = np.zeros((1500, 3))
    for t in range(1, 1500):
        Z[t] = A @ Z[t - 1] + 0.5 * r.standard_normal(3)
    return A, Z


# ---------------------------------------------------------------------------
# Scalers and splitters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["standard", "minmax", "percentile", "robust"])
@pytest.mark.parametrize("per", ["feature", "channel", "global"])
def test_scaler_roundtrip_and_nan(name, per):
    X = rng(1).gamma(2, 3, (120, 4, 5, 3))
    X[3, 1, 1, 0] = np.nan
    s = xf.make_scaler(name, per=per)
    Z = np.asarray(s.fit_transform(X))
    np.testing.assert_allclose(np.asarray(s.inverse_transform(Z)), X, atol=1e-10, equal_nan=True)
    assert np.isnan(Z[3, 1, 1, 0])


def test_robust_scaler_statistics():
    X = rng(2).standard_normal((200, 7))
    s = xf.RobustScaler().fit(X)
    np.testing.assert_allclose(np.asarray(s.center_), np.median(X, 0))
    np.testing.assert_allclose(np.asarray(s.scale_), np.percentile(X, 75, 0) - np.percentile(X, 25, 0))


def test_splitters_partition_and_groups():
    X = np.zeros((103, 1))
    for sp in (xf.KFoldSplit(5), xf.KFoldSplit(4, shuffle=False), xf.BlockTimeSeriesSplit(4, gap=3)):
        folds = list(sp.split(X))
        assert np.array_equal(np.sort(np.concatenate([t for _, t in folds])), np.arange(103))
        assert all(np.intersect1d(a, b).size == 0 for a, b in folds)
    years = np.repeat(np.arange(1981, 2001), 12)[:103]
    for sp in (xf.GroupKFoldSplit(5), xf.LeaveOneGroupOut()):
        assert all(np.intersect1d(years[a], years[b]).size == 0 for a, b in sp.split(X, years))
    tr, va, te = xf.train_val_test_split(100, 0.2, 0.2, gap=5)
    assert tr.max() + 5 < va.min() and va.max() + 5 < te.min()


def test_diebold_mariano_hand_and_size():
    r = rng(3)
    ea, eb = r.standard_normal(50), 1.1 * r.standard_normal(50)
    d = ea ** 2 - eb ** 2
    s = d.mean() / np.sqrt(d.var() / 50) * np.sqrt(49 / 50)
    assert np.isclose(xf.diebold_mariano(ea, eb, max_lag=0, prewhiten=False)["statistic"], s)

    def ar1(n, a):
        x = np.zeros(n)
        e = r.standard_normal(n)
        for i in range(1, n):
            x[i] = a * x[i - 1] + e[i]
        return x
    rej = np.mean([xf.diebold_mariano(ar1(300, .8), ar1(300, .8))["p_value"] < 0.05 for _ in range(400)])
    assert rej < 0.09


# ---------------------------------------------------------------------------
# Tabular and baseline forecasters
# ---------------------------------------------------------------------------

def test_regressor_adapter_modes(var_process):
    _, Z = var_process
    assert xf.RegressorAdapter(RandomForestRegressor(10, random_state=0)).fit(Z[:-1], Z[1:]).mode_ == "native"
    ad = xf.RegressorAdapter(GradientBoostingRegressor(n_estimators=20, random_state=0)).fit(Z[:-1], Z[1:])
    assert ad.mode_ == "per_output"
    sep = GradientBoostingRegressor(n_estimators=20, random_state=0).fit(Z[:-1], Z[1:, 2]).predict(Z[:5])
    np.testing.assert_allclose(ad.predict(Z[:5])[:, 2], sep)
    nd = xf.RegressorAdapter(LinearRegression()).fit(rng(4).standard_normal((50, 4, 2)),
                                                     rng(5).standard_normal((50, 3, 5)))
    assert nd.predict(np.zeros((7, 4, 2))).shape == (7, 3, 5)


def test_recursive_and_direct_recover_linear_dynamics(var_process):
    A, Z = var_process
    rec = xf.RecursiveForecaster(LinearRegression()).fit_series(Z)
    dirc = xf.DirectForecaster(LinearRegression(), leads=[1, 3]).fit_series(Z)
    x0 = Z[1000:1010]
    for lead in (1, 3):
        true = x0 @ np.linalg.matrix_power(A, lead).T
        assert np.abs(np.asarray(rec.predict(x0, lead)) - true).max() < 0.15
        assert np.abs(np.asarray(dirc.predict(x0, lead)) - true).max() < 0.15
    with pytest.raises(ValueError):
        dirc.predict(x0, 2)


def test_optional_boosters(var_process):
    _, Z = var_process
    xgb = pytest.importorskip("xgboost")
    lgb = pytest.importorskip("lightgbm")
    assert xf.RegressorAdapter(xgb.XGBRegressor(n_estimators=10, verbosity=0)).fit(Z[:-1], Z[1:]).mode_ == "native"
    assert xf.RegressorAdapter(lgb.LGBMRegressor(n_estimators=10, verbose=-1)).fit(Z[:-1], Z[1:]).mode_ == "per_output"


def test_baselines(var_process):
    _, Z = var_process
    dp = xf.DampedPersistenceForecaster().fit_series(Z)
    ac = [np.corrcoef(Z[:-1, k], Z[1:, k])[0, 1] for k in range(3)]
    np.testing.assert_allclose(dp.coef_, ac, atol=2e-3)
    x0 = Z[:5]
    np.testing.assert_allclose(np.asarray(dp.predict(x0, 3)), dp.mean_ + dp.coef_ ** 3 * (x0 - dp.mean_))
    np.testing.assert_allclose(np.asarray(xf.PersistenceForecaster().predict(x0, 4)), x0)


def test_pipeline_with_direct_forecaster(var_process):
    _, Z = var_process
    G = Z @ rng(6).standard_normal((3, 40))
    pipe = xf.LIMPipeline(xf.PCA(3), xf.DirectForecaster(LinearRegression(), leads=[1, 2]))
    assert pipe.requires_series
    pipe.fit_series(G[:1000])
    assert np.asarray(pipe.predict(G[1000:1010], 2)).shape == (10, 40)


# ---------------------------------------------------------------------------
# Experiment module
# ---------------------------------------------------------------------------

def test_cv_regression_matches_manual_loop():
    from sklearn.preprocessing import StandardScaler as SkScaler
    r = rng(7)
    X = r.standard_normal((200, 5))
    Y = X @ r.standard_normal((5, 2)) + 0.5 * r.standard_normal((200, 2))
    sp = xf.KFoldSplit(5, seed=1)
    res = xf.cross_validate({"model": LinearRegression, "scaler_x": "standard", "scaler_y": "standard"},
                            X, Y, splitter=sp, n_boot=100)
    P = np.zeros_like(Y)
    for tr, te in sp.split(X):
        sx, sy = SkScaler().fit(X[tr]), SkScaler().fit(Y[tr])
        P[te] = sy.inverse_transform(LinearRegression().fit(sx.transform(X[tr]), sy.transform(Y[tr]))
                                     .predict(sx.transform(X[te])))
    np.testing.assert_allclose(res.predictions[(0, None)]["pred"], P, atol=1e-10)
    row = res.pooled[res.pooled.metric == "rmse"].iloc[0]
    assert row.ci_low <= row.value <= row.ci_high


def test_forecast_cv_pairs_never_cross_split():
    seen = []

    class Probe:
        def fit(self, X0, X1, t0_steps=None, t1_steps=None):
            seen.append((np.asarray(t0_steps), np.asarray(t1_steps)))
            return self

        def predict(self, X, lead, time_steps=None):
            return np.asarray(X)

    Z = rng(8).standard_normal((300, 2)).cumsum(0)
    sp = xf.BlockTimeSeriesSplit(4, gap=5)
    xf.cross_validate({"model": Probe}, Z, task="forecast", leads=[1, 3], splitter=sp, lag=2, n_boot=0)
    for (t0, t1), (tr, te) in zip(seen, sp.split(Z)):
        assert np.all(t1 - t0 == 2)
        assert np.isin(np.r_[t0, t1], tr).all() and not np.isin(np.r_[t0, t1], te).any()


def test_forecast_cv_lim_matches_manual(var_process):
    _, Z = var_process
    sp = xf.BlockTimeSeriesSplit(3, gap=10)
    res = xf.cross_validate({"model": xf.LinearInverseModel}, Z, task="forecast", leads=[4],
                            splitter=sp, n_boot=0)
    for tr, te in sp.split(Z):
        trs, tes = set(tr.tolist()), set(te.tolist())
        i0 = np.array([i for i in tr if i + 1 in trs])
        m = xf.LinearInverseModel().fit(Z[i0], Z[i0 + 1])
        j0 = np.array([i for i in te if i + 4 in tes])
        d = res.predictions[(0, 4)]
        sel = np.isin(d["order"], j0)
        np.testing.assert_allclose(d["pred"][sel], np.asarray(m.predict(Z[j0], 4)), atol=1e-10)


def test_compare_and_ablation(var_process):
    _, Z = var_process
    sp = xf.BlockTimeSeriesSplit(3, gap=10)
    cmp = xf.compare_models({"persistence": {"model": xf.PersistenceForecaster},
                             "LIM": {"model": xf.LinearInverseModel}}, Z, task="forecast",
                            leads=[4], splitter=sp, n_boot=200)
    lim = cmp.table[cmp.table.model == "LIM"].iloc[0]
    assert lim.diff_ci_high < 0 and lim.dm_p < 0.01 and lim.skill_vs_ref > 0.2

    r = rng(9)
    X = r.standard_normal((300, 4))
    Y = 2 * X[:, 0] + X[:, 1] + 0.5 * r.standard_normal(300)
    ab = xf.ablation_study({"model": Ridge, "scaler_x": "standard"},
                           {"no_x0": {"drop_features": [0]}, "no_x3": {"drop_features": [3]}},
                           X, Y, splitter=xf.KFoldSplit(5), n_boot=200)
    t = ab.table.set_index("model")
    assert t.loc["no_x0", "diff_ci_low"] > 0 and t.loc["no_x0", "dm_p"] < 0.01
    assert t.loc["no_x3", "dm_p"] > 0.05


def test_tune_grid_matches_sklearn():
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    r = rng(10)
    X = r.standard_normal((200, 40))
    Y = X[:, :5].sum(1) + r.standard_normal(200)
    sp = xf.KFoldSplit(5, seed=3)
    alphas = [0.01, 0.1, 1, 10, 100]
    tg = xf.tune({"model": Ridge}, {"alpha": alphas}, X, Y, method="grid", splitter=sp)
    tf = np.empty(200, int)
    for k, (_, te) in enumerate(sp.split(X)):
        tf[te] = k
    gs = GridSearchCV(Ridge(), {"alpha": alphas}, cv=PredefinedSplit(tf),
                      scoring="neg_mean_squared_error").fit(X, Y)
    assert tg.best_params["alpha"] == gs.best_params_["alpha"]
    tr = xf.tune({"model": Ridge}, {"alpha": xf.LogUniform(1e-2, 1e3), "scaler_x": ["standard", None]},
                 X, Y, method="random", n_iter=10, splitter=sp)
    assert tr.best_config["params"]["alpha"] == tr.best_params["alpha"]


def test_tune_optuna():
    pytest.importorskip("optuna")
    r = rng(11)
    X = r.standard_normal((150, 10))
    Y = X[:, 0] + 0.3 * r.standard_normal(150)
    res = xf.tune({"model": Ridge}, {"alpha": xf.LogUniform(1e-3, 1e3)}, X, Y, method="optuna",
                  n_iter=15, splitter=xf.KFoldSplit(3))
    assert len(res.table) == 15 and np.isfinite(res.best_score)


def test_nested_cv_no_leak():
    fits = []

    class IndexProbe:
        def __init__(self, alpha=1.0):
            self.alpha = alpha

        def fit(self, X, y):
            fits.append(set(X[:, 0].astype(int).tolist()))
            self.m = Ridge(alpha=self.alpha).fit(X[:, 1:], y)
            return self

        def predict(self, X):
            return self.m.predict(X[:, 1:])

    r = rng(12)
    X = np.column_stack([np.arange(160), r.standard_normal((160, 8))])
    Y = X[:, 1] + r.standard_normal(160)
    outer = xf.KFoldSplit(4, seed=5)
    res = xf.nested_cross_validate({"model": IndexProbe}, {"alpha": [0.1, 10]}, X, Y, outer_splitter=outer,
                                   inner_splitter=xf.KFoldSplit(3, seed=6), method="grid", n_boot=0)
    per = len(fits) // 4
    for k, (_, te) in enumerate(outer.split(X)):
        for j in range(per):
            assert not (fits[k * per + j] & set(te.tolist()))
    assert len(res.best_params) == 4


def test_forecast_shuffle_warning(var_process):
    _, Z = var_process
    with pytest.warns(RuntimeWarning, match="shuffling splitter"):
        xf.cross_validate({"model": xf.LinearInverseModel}, Z[:300], task="forecast",
                          splitter=xf.KFoldSplit(3), n_boot=0)


# ---------------------------------------------------------------------------
# Neural engine (Flax)
# ---------------------------------------------------------------------------

flax = pytest.importorskip("flax")
import flax.linen as nn     # noqa: E402
import optax                # noqa: E402


class _DropNet(nn.Module):
    @nn.compact
    def __call__(self, x, train: bool = False):
        h = nn.Dropout(0.3, deterministic=not train)(nn.relu(nn.Dense(32)(x)))
        return nn.Dense(x.shape[-1])(h)


class _BNNet(nn.Module):
    @nn.compact
    def __call__(self, x, train: bool = False):
        h = nn.BatchNorm(use_running_average=not train)(nn.Dense(32)(x))
        return nn.Dense(x.shape[-1])(nn.relu(h))


@pytest.mark.parametrize("net", [_DropNet, _BNNet])
def test_dropout_batchnorm_train_and_infer(var_process, net):
    _, Z = var_process
    m = xf.NeuralInverseModel(net(), optax.adam(3e-3), epochs=10, batch_size=64, seed=1)
    m.fit(Z[:-1], Z[1:])
    assert m.history_[-1] < m.history_[0]
    p1, p2 = np.asarray(m.predict(Z[:5], 2)), np.asarray(m.predict(Z[:5], 2))
    np.testing.assert_array_equal(p1, p2)
    if net is _BNNet:
        assert float(np.abs(np.asarray(m.state_.batch_stats["BatchNorm_0"]["mean"])).max()) > 0


def test_early_stopping_restores_best(var_process):
    _, Z = var_process

    class Big(nn.Module):
        @nn.compact
        def __call__(self, x):
            return nn.Dense(x.shape[-1])(nn.relu(nn.Dense(128)(x)))

    small = Z[:200]
    m = xf.NeuralInverseModel(Big(), optax.adam(3e-3), epochs=300, batch_size=16, seed=0,
                              validation_fraction=0.25, validation_gap=5, patience=15)
    m.fit(small[:-1], small[1:])
    assert len(m.history_) < 300
    X0 = np.asarray(small[:-1])
    Y = np.asarray(small[1:])[:, None]
    n = X0.shape[0]
    nv = int(round(0.25 * n))
    assert np.isclose(m._batched_eval(X0[n - nv:], Y[n - nv:]), min(m.val_history_), rtol=1e-6)


def test_save_load(var_process):
    _, Z = var_process
    m = xf.NeuralInverseModel(_BNNet(), optax.adam(3e-3), epochs=3, seed=3).fit(Z[:-1], Z[1:])
    path = os.path.join(tempfile.mkdtemp(), "m.msgpack")
    m.save(path)
    m2 = xf.NeuralInverseModel(_BNNet(), optax.adam(3e-3)).load(path, Z[:1])
    np.testing.assert_allclose(np.asarray(m.predict(Z[:10], 3)), np.asarray(m2.predict(Z[:10], 3)))


def test_neural_regressor_shapes_and_cv():
    r = rng(13)
    X = r.standard_normal((300, 6, 6, 2)).astype(np.float32)
    Y = (X[..., 0].mean((1, 2)) - X[..., 1].mean((1, 2)))[:, None].astype(np.float32)

    class FieldToIndex(nn.Module):
        @nn.compact
        def __call__(self, x):
            return nn.Dense(1)(nn.relu(nn.Conv(4, (3, 3))(x)).mean((1, 2)))

    reg = xf.NeuralRegressor(FieldToIndex(), optax.adam(3e-3), epochs=20).fit(X[:200], Y[:200])
    assert np.asarray(reg.predict(X[200:])).shape == (100, 1)
    res = xf.cross_validate({"model": xf.NeuralRegressor,
                             "params": {"network": FieldToIndex(), "optimizer": optax.adam(3e-3),
                                        "epochs": 5}},
                            X, Y, splitter=xf.KFoldSplit(3), n_repeats=2, n_boot=0)
    assert not np.allclose(res.predictions[(0, None)]["pred"], res.predictions[(1, None)]["pred"])


def test_segmented_rollout_chains_stay_in_segment(var_process):
    _, Z = var_process
    seen = {}
    m = xf.NeuralInverseModel(_DropNet(), optax.adam(1e-3), epochs=1, rollout=3)
    orig = m._train

    def spy(X0, Y, validation=None):
        seen["X0"], seen["Y"] = np.asarray(X0), np.asarray(Y)
        return orig(X0, Y, validation)

    m._train = spy
    Zi = np.repeat(np.arange(300.)[:, None], 3, axis=1)     # value = row index
    seg = np.repeat([0, 1, 2], 100)
    m.fit_series(Zi, segment_ids=seg)
    start = seen["X0"][:, 0].astype(int)
    chain = seen["Y"][:, :, 0].astype(int)
    assert np.all(chain == start[:, None] + np.arange(1, 4))
    assert np.all(seg[start] == seg[chain[:, -1]])
