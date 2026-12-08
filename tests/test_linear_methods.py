# xFieldDyn
# Author: Jivesh Dixit
"""
Regression tests for the v0.3.0 review fixes and the new linear methods.

Every test compares against an independent reference (SciPy, NumPy, a literal
port of the published algorithm) or a synthetic system with a known answer.
Run with:  pytest -q tests/test_linear_methods.py
"""

import warnings

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import xarray as xr                                              # noqa: E402
from scipy import signal, stats                                  # noqa: E402
from scipy.linalg import expm, eigh, solve_continuous_lyapunov   # noqa: E402

import xfielddyn as xf                                           # noqa: E402
from xfielddyn import spectral, metrics, validation, diagnostics, filters  # noqa: E402
from xfielddyn.pipeline import make_lagged_pairs                 # noqa: E402
from xfielddyn.decomposition.ceof import _analytic_signal        # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)


def rng(seed):
    return np.random.default_rng(seed)


def seasonal_amplitude(a, steps, period=12):
    c, s = np.cos(2 * np.pi * steps / period), np.sin(2 * np.pi * steps / period)
    coef = np.linalg.lstsq(np.stack([c, s, np.ones_like(c)], 1), a, rcond=None)[0]
    return np.hypot(coef[0], coef[1])


@pytest.fixture(scope="module")
def seasonal_series():
    nt = 12 * 40 + 5
    t = np.arange(nt)
    X = 3 * np.cos(2 * np.pi * t / 12)[:, None] * np.ones((1, 4))
    return t, X + 0.3 * rng(0).standard_normal((nt, 4))


# ---------------------------------------------------------------------------
# 1-2. Pipelines: time axis of preprocessing, back-transform at target time
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["lag", "steps", "series"])
def test_pipeline_removes_seasonal_cycle(seasonal_series, mode):
    t, X = seasonal_series
    pipe = xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel(1.0),
                          preprocessors=[xf.Detrender("harmonic", period=12, n_harmonics=2)])
    if mode == "lag":
        pipe.fit(X[:-1], X[1:], lag=1)
    elif mode == "steps":
        pipe.fit(X[:-1], X[1:], t0_steps=t[:-1], t1_steps=t[1:])
    else:
        pipe.fit_series(X, lag=1)
    r = np.asarray(pipe.preprocessors[0].transform(X, time_steps=t))[:, 0]
    assert seasonal_amplitude(r, t) < 0.01


def test_pipeline_requires_time_for_time_dependent_steps(seasonal_series):
    _, X = seasonal_series
    pipe = xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel(1.0),
                          preprocessors=[xf.Detrender("harmonic", period=12)])
    with pytest.raises(ValueError, match="time-dependent"):
        pipe.fit(X[:-1], X[1:])
    xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel(1.0),
                   preprocessors=[xf.StandardScaler()]).fit(X[:-1], X[1:])


def test_pipeline_adds_climatology_at_verification_time(seasonal_series):
    _, X = seasonal_series
    pipe = xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel(1.0),
                          preprocessors=[xf.Detrender("harmonic", period=12, n_harmonics=2)])
    pipe.fit_series(X, lag=1)
    d = pipe.preprocessors[0]
    init = np.asarray(d.inverse_transform(np.zeros((1, 4)), time_steps=[100]))
    for lead in (3, 6):
        fc = np.asarray(pipe.predict(init, lead, time_steps=[100]))[0]
        target = np.asarray(d.inverse_transform(np.zeros((1, 4)), time_steps=[100 + lead]))[0]
        np.testing.assert_allclose(fc, target, atol=0.02)
    members = np.asarray(pipe.predict(np.repeat(init, 3, 0), 6, time_steps=100))
    assert np.ptp(members[:, 0]) < 1e-12


def test_make_lagged_pairs_segments_gaps_members():
    X = np.arange(10.)[:, None]
    a, b, _, _ = make_lagged_pairs(X, 1, segment_ids=[0] * 5 + [1] * 5)
    assert not np.any((np.asarray(a).ravel() == 4) & (np.asarray(b).ravel() == 5))
    _, _, s0, s1 = make_lagged_pairs(X, 1, time_steps=[0, 1, 2, 5, 6, 7, 10, 11, 12, 13])
    assert np.all(s1 - s0 == 1) and s0.size == 7
    a, b, _, _ = make_lagged_pairs(np.arange(8.)[:, None], 2, segment_ids=[0] * 4 + [1] * 4,
                                   time_steps=[0, 1, 2, 3] * 2)
    assert list(zip(np.asarray(a).ravel(), np.asarray(b).ravel())) == [(0, 2), (1, 3), (4, 6), (5, 7)]


# ---------------------------------------------------------------------------
# 3. Missing values in seasonal anomalies and filtering
# ---------------------------------------------------------------------------

def test_seasonal_anomaly_fits_finite_values_only():
    time = np.arange("1990-01-01", "2010-01-01", dtype="datetime64[D]")
    t = np.arange(time.size).astype(float)
    v = 280 + 20 * np.cos(2 * np.pi * t / 365.25) + 0.002 * t + rng(8).standard_normal(t.size)
    v[2000:2400] = np.nan
    da = xr.DataArray(v[:, None], dims=("time", "pt"), coords={"time": time})
    an = diagnostics.seasonal_anomaly(da, detrend=True).values[:, 0]
    ok = np.isfinite(v)
    cols = [np.ones_like(t)]
    for k in (1, 2, 3):
        cols += [np.cos(2 * np.pi * k * t / 365.25), np.sin(2 * np.pi * k * t / 365.25)]
    A = np.stack(cols + [t / t.size], 1)
    c = np.linalg.lstsq(A[ok], v[ok], rcond=None)[0]
    np.testing.assert_allclose(an[ok], (v - A @ c)[ok], atol=1e-8)
    assert np.isnan(an[~ok]).all()


def test_filter_time_gap_handling():
    time = np.arange("2000-01-01", "2005-06-24", dtype="datetime64[D]")[:2000]
    t = np.arange(2000)
    x = np.sin(2 * np.pi * t / 50) + 0.1 * rng(9).standard_normal(2000)
    xg = x.copy()
    xg[1000] = np.nan
    dd = xr.DataArray(np.stack([x, xg], 1), dims=("time", "pt"), coords={"time": time})
    f = diagnostics.filter_time(dd, kind="lanczos", periods=(20, 100), btype="band",
                                n_weights=101, edge="nan").values
    assert np.isnan(f[:, 1]).sum() - np.isnan(f[:, 0]).sum() == 101
    fg = diagnostics.filter_time(dd, kind="lanczos", periods=(20, 100), btype="band",
                                 n_weights=101, edge="nan", fill_gaps=True).values
    assert np.isnan(fg[:, 1]).sum() - np.isnan(fg[:, 0]).sum() == 1


# ---------------------------------------------------------------------------
# 4. North's rule, sign convention, scaling
# ---------------------------------------------------------------------------

def test_north_rule_checks_last_mode_against_next():
    lam = np.array([10., 5., 2.0, 1.98, 0.5])
    Q = np.linalg.qr(rng(2).standard_normal((50, 5)))[0]
    D = (rng(3).standard_normal((3000, 5)) * np.sqrt(lam)) @ Q.T
    p = xf.PCA(3).fit(D, compute_significance=True, effective_dof=300)
    assert list(p.modes_distinct_) == [True, True, False]
    ev = np.linalg.eigvalsh(np.cov(D.T))[::-1][:3]
    np.testing.assert_allclose(p.significance_errors_, ev * np.sqrt(2 / 300))


def test_pca_sign_and_scaling():
    D = rng(4).standard_normal((500, 30)) @ rng(5).standard_normal((30, 30))
    p = xf.PCA(4).fit(D)
    V = np.asarray(p.components_)
    assert np.all(V[np.arange(4), np.abs(V).argmax(1)] > 0)
    pcs = np.asarray(p.standardized_pcs(D))
    np.testing.assert_allclose(pcs.std(0, ddof=1), 1.0, atol=1e-12)
    Dc = D - D.mean(0)
    np.testing.assert_allclose(np.asarray(p.pattern_maps("regression")), (Dc.T @ pcs / 499).T, atol=1e-10)
    cor = np.array([[np.corrcoef(D[:, j], pcs[:, i])[0, 1] for j in range(30)] for i in range(4)])
    np.testing.assert_allclose(np.asarray(p.pattern_maps("correlation")), cor, atol=1e-10)


def test_pipeline_passes_effective_dof():
    X = rng(6).standard_normal((300, 10))
    pipe = xf.LIMPipeline(xf.PCA(3), xf.LinearInverseModel(1.0))
    pipe.fit(X[:-1], X[1:], compute_significance=True, effective_dof=42)
    assert pipe.decomp.effective_dof_ == 42
    pipe.fit(X[:-1], X[1:], compute_significance=True)
    assert pipe.decomp.effective_dof_ == 299


# ---------------------------------------------------------------------------
# 5-6. CombinedEOF normalisation and MCA permutation test
# ---------------------------------------------------------------------------

def test_rmm_uses_training_std():
    r = rng(7)
    f1, f2 = r.standard_normal((2000, 30)), r.standard_normal((2000, 20))
    ce = xf.CombinedEOF(2).fit([f1, f2])
    np.testing.assert_allclose(np.asarray(ce.normalized_pcs([f1, f2])).std(0), 1.0, atol=1e-6)
    weak = np.asarray(ce.normalized_pcs([0.3 * f1[:400], 0.3 * f2[:400]])).std(0)
    assert np.all(weak < 0.4)


def test_mca_permutation_in_fit_space():
    pvals = []
    for s in range(40):
        r = rng(100 + s)
        m = xf.MCA(1, n_pre_pca=5).fit(r.standard_normal((80, 60)), r.standard_normal((80, 60)))
        pvals.append(m.permutation_test(99, seed=s)[0])
    assert np.mean(np.array(pvals) < 0.05) < 0.15
    r = rng(3)
    z = r.standard_normal(150)
    X = r.standard_normal((150, 200)) + 0.8 * np.outer(z, r.standard_normal(200))
    Y = r.standard_normal((150, 200)) + 0.8 * np.outer(z, r.standard_normal(200))
    m = xf.MCA(2, n_pre_pca=5).fit(X, Y)
    assert m.permutation_test(99)[0] < 0.05
    assert m.permutation_test(99, block_length=10)[0] < 0.05


# ---------------------------------------------------------------------------
# 7-8. Dispersion curves and Wheeler-Kiladis background
# ---------------------------------------------------------------------------

def test_dispersion_curves_sides_and_n0_relation():
    s = np.array([-5., -1., 0., 1., 5.])
    dc = spectral.dispersion_curves(equivalent_depths=(25.0,), wavenumbers=s)
    assert np.isnan(dc["er"][25.0][1][s > 0]).all()
    assert np.isnan(dc["mrg"][25.0][1][s > 0]).all()
    assert np.isnan(dc["ig0"][25.0][1][s < 0]).all()
    assert np.isnan(dc["kelvin"][25.0][1][s < 0]).all()
    c, beta = np.sqrt(9.81 * 25), 2 * 7.292e-5 / 6.371e6
    np.testing.assert_allclose(dc["kelvin"][25.0][1][3], c / (2 * np.pi * 6.371e6) * 86400)
    for w in ("mrg", "ig0"):
        k, f = dc[w][25.0]
        ok = np.isfinite(f)
        ks = k[ok] / 6.371e6 * np.sqrt(c / beta)
        om = f[ok] * 2 * np.pi / 86400 / np.sqrt(beta * c)
        np.testing.assert_allclose(om ** 2 - ks * om - 1, 0, atol=1e-12)


def _wk121(x):
    y = x.copy()
    y[0], y[-1] = (3 * x[0] + x[1]) / 4, (3 * x[-1] + x[-2]) / 4
    y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return y


def test_wk_background_matches_ncl_loops():
    r = rng(4)
    nt, nlat, nlon = 600, 8, 72
    lat = np.linspace(-15, 15, nlat)
    X = r.standard_normal((nt, nlat, nlon)).cumsum(0) * 0.1 + r.standard_normal((nt, nlat, nlon))
    out = spectral.wheeler_kiladis(X, lat)
    f, k = out["frequency"], out["wavenumber"]
    ref = 0.5 * (out["power_sym"] + out["power_asym"])
    pos, kc = np.where(f > 0)[0], np.where(np.abs(k) <= 27)[0]
    for tt in pos:
        for _ in range(5 if f[tt] < 0.1 else 10 if f[tt] < 0.2 else 20 if f[tt] < 0.3 else 40):
            ref[tt, kc] = _wk121(ref[tt, kc])
    p8 = pos[f[pos] <= 0.8]
    for j in kc:
        for _ in range(10):
            ref[p8, j] = _wk121(ref[p8, j])
    np.testing.assert_allclose(out["background"][pos], ref[pos], rtol=1e-12)
    assert np.isnan(out["background"][f == 0]).all()
    with pytest.raises(ValueError):
        spectral.split_symmetric(X, np.linspace(-10, 20, nlat))


# ---------------------------------------------------------------------------
# 9. Xarray wrapper: missing values and time axis
# ---------------------------------------------------------------------------

def test_xarray_predict_selects_training_points():
    lat, lon = np.linspace(-20, 20, 9), np.linspace(0, 350, 36)
    Xg = rng(6).standard_normal((300, 9, 36))
    Xg[:, 0, :3] = np.nan
    da = xr.DataArray(Xg, dims=("time", "lat", "lon"),
                      coords={"time": np.arange(300), "lat": lat, "lon": lon})
    m = xf.XarrayLIMPipeline(xf.LIMPipeline(xf.PCA(5), xf.LinearInverseModel(1.0)))
    m.fit(da.isel(time=slice(None, -1)), da.isel(time=slice(1, None)))
    init = da.isel(time=10)
    ok = m.predict(init, [1])
    shuffled = m.predict(init.isel(lon=rng(1).permutation(36)), [1]).sortby("lon")
    np.testing.assert_allclose(shuffled.values, ok.values, equal_nan=True)
    bad = init.copy()
    bad[4, 20] = np.nan
    with pytest.raises(ValueError, match="missing"):
        m.predict(bad, [1])
    assert m.predict(bad, [1], nan_policy="zero").shape == ok.shape


def test_xarray_monthly_ensemble_harmonic_detrend():
    lat, lon = np.linspace(-20, 20, 9), np.linspace(0, 350, 36)
    times = np.arange("1980-01", "2020-01", dtype="datetime64[M]").astype("datetime64[ns]")
    t = np.arange(times.size)
    data = 3 * np.cos(2 * np.pi * t / 12)[:, None, None, None] + \
        0.3 * rng(6).standard_normal((times.size, 3, 9, 36))
    da = xr.DataArray(data, dims=("time", "member", "lat", "lon"),
                      coords={"time": times, "member": [0, 1, 2], "lat": lat, "lon": lon})
    pipe = xf.LIMPipeline(xf.PCA(4), xf.LinearInverseModel(1.0),
                          preprocessors=[xf.Detrender("harmonic", period=12, n_harmonics=2)])
    xm = xf.XarrayLIMPipeline(pipe).fit(da.isel(time=slice(None, -1)),
                                        da.isel(time=slice(1, None)), ensemble_dim="member")
    clim = da.isel(member=0).groupby("time.month").mean()
    init = da.isel(time=6).copy(data=np.broadcast_to(clim.sel(month=7).values, (3, 9, 36)).copy())
    fc = xm.predict(init, [1, 6])
    for i, lead in enumerate((1, 6)):
        tm = (7 + lead - 1) % 12 + 1
        assert abs(float(fc.isel(lead_time=i).mean()) - float(clim.sel(month=tm).mean())) < 0.02


def test_time_axis_monthly_daily_cftime():
    from xfielddyn.wrappers import TimeAxis
    mon = np.arange("2000-01", "2010-01", dtype="datetime64[M]").astype("datetime64[D]") + np.timedelta64(14, "D")
    ta = TimeAxis().fit(mon)
    np.testing.assert_array_equal(ta.steps(mon[[0, 1, 2, 12]]), [0, 1, 2, 12])
    day = np.arange("2000-01-01", "2000-03-01", dtype="datetime64[D]")
    np.testing.assert_array_equal(TimeAxis().fit(day).steps(day[[0, 31, 59]]), [0, 31, 59])
    cftime = pytest.importorskip("cftime")
    cf = np.array([cftime.DatetimeNoLeap(2000, m, 15) for m in range(1, 13)])
    np.testing.assert_array_equal(TimeAxis().fit(cf).steps(cf[[0, 11]]), [0, 11])


# ---------------------------------------------------------------------------
# 10. Complex EOF
# ---------------------------------------------------------------------------

def test_ceof_analytic_signal_and_edges():
    x = rng(7).standard_normal((257, 3))
    np.testing.assert_allclose(np.asarray(_analytic_signal(x)), signal.hilbert(x, axis=0), atol=1e-12)
    tt, xx = np.arange(4000), np.linspace(0, 2 * np.pi, 40, endpoint=False)
    wave = np.cos(xx[None, :] - 2 * np.pi * tt[:, None] / 45) + 0.1 * rng(7).standard_normal((4000, 40))
    ce = xf.ComplexEOF(1).fit(wave)
    full = np.abs(np.asarray(ce.transform(wave)))[:, 0]
    seg = np.abs(np.asarray(ce.transform(wave[1000:1100])))[:, 0]
    assert np.all(seg[:5] / full[1000:1005] > 0.85)
    assert np.max(np.abs(seg[20:80] / full[1020:1080] - 1)) < 0.03
    ph = np.unwrap(np.angle(np.asarray(ce.components_[0])))
    assert abs(np.polyfit(np.arange(40), ph, 1)[0] + 2 * np.pi / 40) < 1e-3   # decreases eastward
    noise = rng(8).standard_normal((300, 5)).cumsum(0)
    assert np.isfinite(np.asarray(xf.ComplexEOF(2).fit(noise).temporal_amplitude_)).all()


# ---------------------------------------------------------------------------
# Smaller fixes
# ---------------------------------------------------------------------------

def _duchon_reference(window, cutoff):
    order = ((window - 1) // 2) + 1
    nwts = 2 * order + 1
    w = np.zeros(nwts)
    n = nwts // 2
    w[n] = 2 * cutoff
    k = np.arange(1., n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    ff = np.sin(2 * np.pi * cutoff * k) / (np.pi * k)
    w[n - 1:0:-1] = ff * sigma
    w[n + 1:-1] = ff * sigma
    return w[1:-1]


@pytest.mark.parametrize("nw,fc", [(21, 1 / 23), (201, 1 / 100), (3, 0.2)])
def test_lanczos_weights_match_duchon(nw, fc):
    np.testing.assert_allclose(filters.lanczos_weights(fc, nw), _duchon_reference(nw, fc), atol=1e-15)


@pytest.fixture(scope="module")
def ou_process():
    L = np.array([[-0.10, 0.30, 0.0], [-0.30, -0.10, 0.0], [0.0, 0.0, -0.05]])
    Q = np.diag([0.2, 0.2, 0.1])
    C0 = solve_continuous_lyapunov(L, -Q)
    G1 = expm(L)
    B = np.linalg.cholesky(C0 - G1 @ C0 @ G1.T)
    r = rng(9)
    X = np.zeros((20000, 3))
    for i in range(1, 20000):
        X[i] = G1 @ X[i - 1] + B @ r.standard_normal(3)
    return L, X


def test_lim_centering_and_forecast(ou_process):
    L, X = ou_process
    off = np.array([5., -3., 10.])
    m = xf.LinearInverseModel(1.0).fit(X[:-1] + off, X[1:] + off)
    assert np.abs(np.asarray(m.L) - L).max() < 0.02
    assert np.abs(np.asarray(xf.LinearInverseModel(1.0, center=False)
                             .fit(X[:-1] + off, X[1:] + off).L) - L).max() > 0.05
    mu, x0 = np.asarray(m.mean_), off + np.array([1., 0, 0])
    np.testing.assert_allclose(np.asarray(m.predict(x0[None], 3.0))[0],
                               mu + expm(np.asarray(m.L) * 3) @ (x0 - mu))
    np.testing.assert_allclose(np.asarray(xf.LinearInverseModel(1.0).fit_series(X + off).L),
                               np.asarray(m.L))


def test_lim_optimal_growth_norms(ou_process):
    _, X = ou_process
    m = xf.LinearInverseModel(1.0).fit_series(X)
    G = expm(np.asarray(m.L) * 4)
    A = rng(1).standard_normal((3, 3))
    M, w = A @ A.T + 3 * np.eye(3), np.array([1., 0.5, 0.])
    for Mi, Ni in ((None, None), (M, None), (None, np.outer(w, w)), (M, np.outer(w, w))):
        o = m.optimal_initial_condition(4.0, 1, Mi, Ni)
        MM = np.eye(3) if Mi is None else Mi
        NN = np.eye(3) if Ni is None else Ni
        np.testing.assert_allclose(o["amplification"][0], eigh(G.T @ NN @ G, MM)[0][-1], rtol=1e-10)
        x = o["initial"][:, 0]
        assert abs(x @ MM @ x - 1) < 1e-10


def test_lim_stochastic_trajectory(ou_process):
    _, X = ou_process
    m = xf.LinearInverseModel(1.0).fit_series(X)
    traj = np.asarray(m.integrate_stochastic(np.zeros(3), 1000, dt=0.05, seed=1))
    fin = np.asarray(m.integrate_stochastic(np.zeros(3), 1000, dt=0.05, seed=1, return_trajectory=False))
    assert traj.shape == (1000, 1, 3)
    np.testing.assert_allclose(traj[-1], fin)
    assert not np.allclose(traj[0], 0.0)


def test_red_noise_and_welch_dof():
    assert spectral.welch_dof(128, 128, 10) == 20.0
    seg, step, starts = spectral._welch_setup(4096, 128, 0.5)
    nu = spectral.welch_dof(seg, step, starts.size)
    r = rng(5)
    vals = np.array([spectral.power_spectrum(r.standard_normal(4096), 128)[1][5:60] for _ in range(300)])
    assert abs(2 * vals.mean() ** 2 / vals.var() / nu - 1) < 0.1
    a = np.zeros(100000)
    e = r.standard_normal(a.size)
    for i in range(1, a.size):
        a[i] = 0.7 * a[i - 1] + e[i]
    f, p = spectral.power_spectrum(a, 256, sample_spacing=0.5)
    null, _, _ = spectral.red_noise_spectrum(a, f, sample_spacing=0.5)
    assert abs(np.mean(p[1:] / null[1:]) - 1) < 0.05


def test_acc_axis():
    r = rng(10)
    o = r.standard_normal((50, 6, 8))
    f = 0.6 * o + 0.8 * r.standard_normal(o.shape)
    w = np.cos(np.deg2rad(np.linspace(-30, 30, 6)))[None, :, None]
    sp = metrics.anomaly_correlation_coefficient(f, o, climatology=0, weights=w, axis=(1, 2))
    ref = [metrics.anomaly_correlation_coefficient(f[t], o[t], climatology=0, weights=w[0]) for t in range(50)]
    np.testing.assert_allclose(sp, ref)
    tm = metrics.anomaly_correlation_coefficient(f, o, axis=0)
    np.testing.assert_allclose(tm[2, 3], np.corrcoef(f[:, 2, 3], o[:, 2, 3])[0, 1])


# ---------------------------------------------------------------------------
# New methods
# ---------------------------------------------------------------------------

def test_regression_map():
    r = rng(11)
    T = 400
    idx = np.zeros(T)
    for t in range(1, T):
        idx[t] = 0.8 * idx[t - 1] + r.standard_normal()
    F = 2.0 * np.roll(idx, 3)[:, None] * np.linspace(0, 1, 5)[None, :] + r.standard_normal((T, 5))
    out = xf.regression_map(F, idx, lag=3, n_eff="none")
    lr = stats.linregress(idx[:-3], F[3:, 2])
    np.testing.assert_allclose([out["slope"][2], out["intercept"][2], out["correlation"][2], out["p_value"][2]],
                               [lr.slope, lr.intercept, lr.rvalue, lr.pvalue], rtol=1e-10)
    b = xf.regression_map(F, idx, lag=3)
    rx = validation.autocorrelation(idx[:-3], 1)[1]
    ry = validation.autocorrelation(F[3:, 4], 1)[1]
    np.testing.assert_allclose(b["n_eff"][4], (T - 3) * (1 - rx * ry) / (1 + rx * ry))


def test_multiple_regression_map():
    r = rng(12)
    T = 300
    Z = r.standard_normal((T, 2))
    G = 1.5 * Z[:, :1] - 0.7 * Z[:, 1:] + r.standard_normal((T, 4))
    G[10, 2] = np.nan
    mr = xf.multiple_regression_map(G, Z)
    A = np.column_stack([np.ones(T), Z])
    beta = np.linalg.lstsq(A, G[:, 0], rcond=None)[0]
    res = G[:, 0] - A @ beta
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (res @ res / (T - 3)))
    np.testing.assert_allclose(mr["coefficients"][:, 0], beta[1:])
    np.testing.assert_allclose(mr["std_error"][:, 0], se[1:])
    ok = np.isfinite(G[:, 2])
    np.testing.assert_allclose(mr["coefficients"][:, 2], np.linalg.lstsq(A[ok], G[ok, 2], rcond=None)[0][1:])


def test_fdr_matches_scipy():
    r = rng(13)
    p = r.random(1000)
    p[:50] = r.random(50) * 1e-4
    out = validation.fdr_significance(p, alpha_fdr=0.05)
    np.testing.assert_array_equal(out["significant"], stats.false_discovery_control(p) <= 0.05)


def test_cca_against_eigenproblem_and_ols():
    r = rng(13)
    n = 300
    s1, s2 = r.standard_normal(n), r.standard_normal(n)
    X = np.outer(s1, r.standard_normal(80)) + 0.7 * np.outer(s2, r.standard_normal(80)) + r.standard_normal((n, 80))
    Y = 0.8 * np.outer(s1, r.standard_normal(500)) + 0.4 * np.outer(s2, r.standard_normal(500)) + r.standard_normal((n, 500))

    def pcs(A, k):
        Ac = A - A.mean(0)
        return Ac @ np.linalg.svd(Ac, full_matrices=False)[2][:k].T

    c = xf.CCA(3, n_pre_pca=(8, 8)).fit(X, Y)
    Px, Py = pcs(X, 8), pcs(Y, 8)
    Sxx, Syy, Sxy = np.cov(Px.T), np.cov(Py.T), np.cov(Px.T, Py.T)[:8, 8:]
    ev = np.sort(np.linalg.eigvals(np.linalg.solve(Sxx, Sxy) @ np.linalg.solve(Syy, Sxy.T)).real)[::-1]
    np.testing.assert_allclose(c.canonical_correlations_, np.sqrt(ev[:3]), rtol=1e-8)
    u, v = c.transform(X, Y)
    np.testing.assert_allclose(np.corrcoef(u.T), np.eye(3), atol=1e-10)
    full = xf.CCA(6, n_pre_pca=(8, 6)).fit(X, Y)
    Ey = np.linalg.svd(Y - Y.mean(0), full_matrices=False)[2][:6].T
    D = np.column_stack([np.ones(n), Px])
    ols = D @ np.linalg.lstsq(D, (Y - Y.mean(0)) @ Ey, rcond=None)[0] @ Ey.T + Y.mean(0)
    np.testing.assert_allclose(full.predict(X), ols, atol=1e-10)


def test_varimax_reference_and_recovery():
    x = np.arange(120)
    pats = np.stack([np.exp(-0.5 * ((x - c) / 10) ** 2) for c in (25, 60, 95)])
    r = rng(15)
    X = (r.standard_normal((1500, 3)) * [2.0, 1.95, 1.9]) @ pats + 0.3 * r.standard_normal((1500, 120))
    reof = xf.RotatedPCA(3).fit(X)
    pca = xf.PCA(3).fit(X)
    C = np.asarray(reof.unit_components_)
    best = [max(abs(np.corrcoef(C[i], pats[j])[0, 1]) for i in range(3)) for j in range(3)]
    assert min(best) > 0.99
    np.testing.assert_allclose(np.asarray(reof.inverse_transform(reof.transform(X))),
                               np.asarray(pca.inverse_transform(pca.transform(X))), atol=1e-10)
    sc = np.asarray(reof.transform(X))
    np.testing.assert_allclose(np.corrcoef(sc.T), np.eye(3), atol=1e-10)


def test_cslim_recovers_periodic_propagators():
    r = rng(16)
    P = 4
    G = np.stack([np.array([[0.9 * np.cos(a), -0.9 * np.sin(a)], [0.9 * np.sin(a), 0.6]])
                  for a in (0.1, 0.5, 0.9, 0.3)])
    N = [np.diag([0.5, 0.2]), np.diag([0.1, 0.4]), np.diag([0.3, 0.3]), np.diag([0.6, 0.1])]
    X = np.zeros((100000, 2))
    for t in range(1, X.shape[0]):
        j = (t - 1) % P
        X[t] = G[j] @ X[t - 1] + np.linalg.cholesky(N[j]) @ r.standard_normal(2)
    m = xf.CyclostationaryLIM(period=P).fit_series(X)
    assert np.abs(m.G_ - G).max() < 0.02
    for j in range(P):
        np.testing.assert_allclose(np.diag(m.noise_covariance_[j]), np.diag(N[j]), atol=0.02)
    # window pooling equals the pooled estimate by hand
    mw = xf.CyclostationaryLIM(period=P, window=3).fit_series(X)
    X0, X1 = X[:-1] - mw.mean_, X[1:] - mw.mean_
    ph = np.arange(X.shape[0] - 1) % P
    sel = np.isin(ph, [3, 0, 1])
    c0 = X0[sel].T @ X0[sel]
    c1 = X1[sel].T @ X0[sel]
    np.testing.assert_allclose(mw.G_[0], c1 @ np.linalg.inv(c0), atol=1e-10)
    # period 1 is the stationary LIM
    c1m = xf.CyclostationaryLIM(period=1).fit_series(X)
    np.testing.assert_allclose(c1m.propagator(0, 3),
                               np.asarray(xf.LinearInverseModel(1.0).fit_series(X).propagator(3.0)), atol=1e-8)


def test_hindcast_climatology():
    r = rng(17)
    n_init, n_lead = 30, 4
    drift = np.array([0.0, 0.5, 1.0, 1.5])[None, :, None]
    months = np.tile([1, 7], n_init // 2)
    H = drift + (months == 7)[:, None, None] * 2.0 + r.standard_normal((n_init, n_lead, 3))
    H[3, 1, 0] = np.nan
    hc = xf.HindcastClimatology()
    a = hc.fit_transform(H, groups=months)
    for mth in (1, 7):
        np.testing.assert_allclose(np.nanmean(a[months == mth], axis=0), 0, atol=1e-12)
    loo = xf.HindcastClimatology(cross_validate=True).fit_transform(H, groups=months)
    i = 5
    same = np.where(months == months[i])[0]
    ref = H[i] - np.nanmean(H[same[same != i]], axis=0)
    np.testing.assert_allclose(loo[i], ref, atol=1e-12)


def test_category_metrics_and_roc():
    r = rng(18)
    P = np.array([[0.2, 0.5, 0.3]])
    assert abs(metrics.ranked_probability_score(P, np.array([2])) - 0.53) < 1e-12
    oc = r.integers(0, 3, 200).astype(float)
    assert metrics.ranked_probability_skill_score(np.eye(3)[oc.astype(int)], oc) == 1.0
    assert abs(metrics.ranked_probability_skill_score(np.full((200, 3), 1 / 3), oc)) < 1e-12
    x = r.standard_normal(2000)
    ev = (x + r.standard_normal(2000) > 1).astype(float)
    prob = np.round(1 / (1 + np.exp(-2 * x)), 1)
    u = stats.mannwhitneyu(prob[ev == 1], prob[ev == 0]).statistic / (ev.sum() * (1 - ev).sum())
    assert abs(metrics.roc_curve(prob, ev)["area"] - u) < 1e-12
    o = r.standard_normal((40, 5))
    assert metrics.mean_squared_skill_score(o, o, axis=0).min() == 1.0


def test_cross_spectrum_matches_scipy():
    r = rng(19)
    x = r.standard_normal(4096)
    y = np.roll(x, 3) + 0.5 * r.standard_normal(4096)
    cs = spectral.cross_spectrum(x, y, 128)
    win = spectral._taper(128, 0.1)
    _, coh = signal.coherence(x, y, window=win, nperseg=128, noverlap=64, detrend="constant")
    _, pxy = signal.csd(x, y, window=win, nperseg=128, noverlap=64, detrend="constant")
    np.testing.assert_allclose(cs["coherence"], coh, atol=1e-12)
    d = np.angle(np.exp(1j * (cs["phase"] - np.angle(pxy))))[1:-1]
    np.testing.assert_allclose(d, 0, atol=1e-12)
